import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_postprocess_cpp = r"""
#include <torch/extension.h>

torch::Tensor postprocess_cuda(
    torch::Tensor input,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor norm_weight,
    torch::Tensor norm_bias,
    int64_t groups);
"""

_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float transformed_value(
    const float* input,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    int64_t base,
    int64_t local_idx,
    int64_t spatial,
    int64_t group,
    int64_t channels_per_group) {
    const int64_t channel = group * channels_per_group + local_idx / spatial;
    const float v =
        (input[base + local_idx] + conv_bias[channel] + bias[channel])
        * scale[channel];
    return 1.0f / (1.0f + __expf(-v));
}

__global__ void partial_statistics_kernel(
    const float* input,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    float* partials,
    int64_t groups,
    int64_t channels,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t group_size,
    int chunks,
    int64_t total_groups,
    int chunk_size) {
    constexpr int THREADS = 256;
    __shared__ float means[THREADS];
    __shared__ float m2s[THREADS];
    __shared__ int counts[THREADS];

    const int64_t block = blockIdx.x;
    const int64_t group_id = block / chunks;
    const int chunk = block % chunks;
    if (group_id >= total_groups) return;

    const int64_t n = group_id / groups;
    const int64_t group = group_id % groups;
    const int64_t base =
        n * channels * spatial + group * channels_per_group * spatial;
    const int64_t start = static_cast<int64_t>(chunk) * chunk_size;
    const int64_t end = min(start + chunk_size, group_size);

    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;

    for (int64_t idx = start + threadIdx.x; idx < end; idx += THREADS) {
        const float value = transformed_value(
            input, conv_bias, bias, scale, base, idx, spatial,
            group, channels_per_group);
        ++count;
        const float delta = value - mean;
        mean += delta / static_cast<float>(count);
        const float delta2 = value - mean;
        m2 += delta * delta2;
    }

    means[threadIdx.x] = mean;
    m2s[threadIdx.x] = m2;
    counts[threadIdx.x] = count;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const int count_a = counts[threadIdx.x];
            const int count_b = counts[threadIdx.x + stride];
            if (count_b != 0) {
                if (count_a == 0) {
                    means[threadIdx.x] = means[threadIdx.x + stride];
                    m2s[threadIdx.x] = m2s[threadIdx.x + stride];
                    counts[threadIdx.x] = count_b;
                } else {
                    const float delta =
                        means[threadIdx.x + stride] - means[threadIdx.x];
                    const int combined = count_a + count_b;
                    means[threadIdx.x] +=
                        delta * (static_cast<float>(count_b) / combined);
                    m2s[threadIdx.x] += m2s[threadIdx.x + stride]
                        + delta * delta
                            * (static_cast<float>(count_a) * count_b / combined);
                    counts[threadIdx.x] = combined;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t partial_idx = (group_id * chunks + chunk) * 3;
        partials[partial_idx] = means[0];
        partials[partial_idx + 1] = m2s[0];
        partials[partial_idx + 2] = static_cast<float>(counts[0]);
    }
}

__global__ void group_statistics_kernel(
    const float* partials,
    float* statistics,
    int chunks,
    int64_t total_groups) {
    const int64_t group_id = blockIdx.x;
    if (group_id >= total_groups || threadIdx.x != 0) return;

    float count = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int64_t idx = (group_id * chunks + chunk) * 3;
        const float next_mean = partials[idx];
        const float next_m2 = partials[idx + 1];
        const float next_count = partials[idx + 2];

        if (next_count != 0.0f) {
            if (count == 0.0f) {
                count = next_count;
                mean = next_mean;
                m2 = next_m2;
            } else {
                const float delta = next_mean - mean;
                const float combined = count + next_count;
                mean += delta * (next_count / combined);
                m2 += next_m2
                    + delta * delta * (count * next_count / combined);
                count = combined;
            }
        }
    }

    const float variance = m2 / count;
    statistics[group_id * 2] = mean;
    statistics[group_id * 2 + 1] = rsqrtf(variance + 1.0e-5f);
}

__global__ void output_kernel(
    const float* input,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    const float* norm_weight,
    const float* norm_bias,
    const float* statistics,
    float* output,
    int64_t numel,
    int64_t channels,
    int64_t spatial,
    int64_t groups,
    int64_t channels_per_group) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    const int64_t channel = (idx / spatial) % channels;
    const int64_t n = idx / (channels * spatial);
    const int64_t group = channel / channels_per_group;
    const int64_t group_id = n * groups + group;
    const float mean = statistics[group_id * 2];
    const float rstd = statistics[group_id * 2 + 1];

    const float v =
        (input[idx] + conv_bias[channel] + bias[channel]) * scale[channel];
    const float z = 1.0f / (1.0f + __expf(-v));
    output[idx] = (z - mean) * rstd * norm_weight[channel] + norm_bias[channel];
}

torch::Tensor postprocess_cuda(
    torch::Tensor input,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor norm_weight,
    torch::Tensor norm_bias,
    int64_t groups) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const int64_t batch = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t spatial = input.size(2) * input.size(3);
    TORCH_CHECK(groups > 0 && channels % groups == 0,
                "invalid number of groups");

    const int64_t channels_per_group = channels / groups;
    const int64_t group_size = channels_per_group * spatial;
    const int64_t total_groups = batch * groups;
    constexpr int chunk_size = 4096;
    const int chunks =
        static_cast<int>((group_size + chunk_size - 1) / chunk_size);

    auto partials = torch::empty({total_groups, chunks, 3}, input.options());
    auto statistics = torch::empty({total_groups, 2}, input.options());
    auto output = torch::empty_like(input);

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t partial_blocks = total_groups * chunks;

    partial_statistics_kernel<<<
        static_cast<unsigned int>(partial_blocks), 256, 0, stream>>>(
        input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        partials.data_ptr<float>(),
        groups,
        channels,
        spatial,
        channels_per_group,
        group_size,
        chunks,
        total_groups,
        chunk_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    group_statistics_kernel<<<
        static_cast<unsigned int>(total_groups), 32, 0, stream>>>(
        partials.data_ptr<float>(),
        statistics.data_ptr<float>(),
        chunks,
        total_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int output_threads = 256;
    const int64_t output_blocks =
        (input.numel() + output_threads - 1) / output_threads;
    output_kernel<<<
        static_cast<unsigned int>(output_blocks), output_threads, 0, stream>>>(
        input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        norm_weight.data_ptr<float>(),
        norm_bias.data_ptr<float>(),
        statistics.data_ptr<float>(),
        output.data_ptr<float>(),
        input.numel(),
        channels,
        spatial,
        groups,
        channels_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_postprocess = load_inline(
    name="fused_postprocess_groupnorm_cuda_with_conv_bias",
    cpp_sources=_postprocess_cpp,
    cuda_sources=_postprocess_cuda,
    functions=["postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by fused add, multiply, sigmoid, and GroupNorm.
    The convolution bias is added inside the custom postprocessing kernels.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        num_groups,
        bias_shape,
        scale_shape,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        # Defer convolution bias addition to the postprocessing kernels.
        x = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _postprocess.postprocess_cuda(
            x,
            self.conv.bias,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
        )
