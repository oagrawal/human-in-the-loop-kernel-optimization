import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_gn(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t num_groups,
    double eps);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {
constexpr int THREADS = 256;
constexpr int CHUNK_SIZE = 16384;

__device__ __forceinline__ float transform_value(
    float x, float bias, float scale) {
    const float z = (x + bias) * scale;
    return 1.0f / (1.0f + expf(-z));
}

__global__ void partial_moments_kernel(
    const float* x,
    const float* bias,
    const float* scale,
    float* partials,
    int64_t spatial,
    int64_t elements_per_group,
    int channels_per_group,
    int groups_per_batch,
    int chunks) {
    const int chunk = blockIdx.x;
    const int group_index = blockIdx.y;
    const int64_t start = static_cast<int64_t>(chunk) * CHUNK_SIZE;
    const int64_t candidate_end = start + CHUNK_SIZE;
    const int64_t end =
        candidate_end < elements_per_group ? candidate_end : elements_per_group;
    const int64_t base =
        static_cast<int64_t>(group_index) * elements_per_group;
    const int group_within_batch = group_index % groups_per_batch;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int channel_in_group = static_cast<int>(i / spatial);
        const int channel =
            group_within_batch * channels_per_group + channel_in_group;
        const float v = transform_value(
            x[base + i], bias[channel], scale[channel]);
        sum += v;
        sum_sq += v * v;
    }

    __shared__ float sums[THREADS];
    __shared__ float sums_sq[THREADS];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t offset =
            (static_cast<int64_t>(group_index) * chunks + chunk) * 2;
        partials[offset] = sums[0];
        partials[offset + 1] = sums_sq[0];
    }
}

__global__ void normalize_kernel(
    const float* x,
    const float* bias,
    const float* scale,
    const float* gamma,
    const float* beta,
    const float* partials,
    float* output,
    int64_t spatial,
    int64_t elements_per_group,
    int channels_per_group,
    int groups_per_batch,
    int chunks,
    float eps) {
    const int chunk = blockIdx.x;
    const int group_index = blockIdx.y;
    const int64_t start = static_cast<int64_t>(chunk) * CHUNK_SIZE;
    const int64_t candidate_end = start + CHUNK_SIZE;
    const int64_t end =
        candidate_end < elements_per_group ? candidate_end : elements_per_group;
    const int64_t base =
        static_cast<int64_t>(group_index) * elements_per_group;

    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        const int64_t partial_base =
            static_cast<int64_t>(group_index) * chunks * 2;
        for (int i = 0; i < chunks; ++i) {
            sum += partials[partial_base + 2 * i];
            sum_sq += partials[partial_base + 2 * i + 1];
        }

        const float count = static_cast<float>(elements_per_group);
        const float mean = sum / count;
        const float variance = fmaxf(sum_sq / count - mean * mean, 0.0f);
        mean_shared = mean;
        inv_std_shared = rsqrtf(variance + eps);
    }
    __syncthreads();

    const int group_within_batch = group_index % groups_per_batch;
    const int channel_base = group_within_batch * channels_per_group;

    for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int channel =
            channel_base + static_cast<int>(i / spatial);
        const int64_t index = base + i;

        const float v = transform_value(x[index], bias[channel], scale[channel]);
        const float normalized = (v - mean_shared) * inv_std_shared;
        output[index] = normalized * gamma[channel] + beta[channel];
    }
}
} // namespace

torch::Tensor fused_gn(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t num_groups,
    double eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(num_groups > 0, "num_groups must be positive");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    TORCH_CHECK(channels % num_groups == 0, "channels must be divisible by num_groups");

    const int64_t spatial = height * width;
    const int channels_per_group = static_cast<int>(channels / num_groups);
    const int64_t elements_per_group =
        static_cast<int64_t>(channels_per_group) * spatial;
    const int groups_per_batch = static_cast<int>(num_groups);
    const int total_groups = static_cast<int>(n * num_groups);
    const int chunks = static_cast<int>(
        (elements_per_group + CHUNK_SIZE - 1) / CHUNK_SIZE);

    auto output = torch::empty_like(x);
    auto partials = torch::empty({total_groups, chunks, 2}, x.options());

    const dim3 grid(chunks, total_groups);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    partial_moments_kernel<<<grid, THREADS, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        partials.data_ptr<float>(),
        spatial,
        elements_per_group,
        channels_per_group,
        groups_per_batch,
        chunks);

    normalize_kernel<<<grid, THREADS, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        partials.data_ptr<float>(),
        output.data_ptr<float>(),
        spatial,
        elements_per_group,
        channels_per_group,
        groups_per_batch,
        chunks,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_fused_group_norm_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_gn"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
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
        self._fused_extension = _get_extension()

    def forward(self, x):
        x = self.conv(x)
        return self._fused_extension.fused_gn(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
