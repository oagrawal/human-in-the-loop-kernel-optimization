import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor fused_post(
    torch::Tensor conv,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t groups);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int TILE_SIZE = 8192;

__device__ __forceinline__ void welford_add(
    int& count, float& mean, float& m2, float value) {
    ++count;
    const float delta = value - mean;
    mean += delta / static_cast<float>(count);
    const float delta2 = value - mean;
    m2 += delta * delta2;
}

__device__ __forceinline__ void welford_merge(
    int& count_a, float& mean_a, float& m2_a,
    int count_b, float mean_b, float m2_b) {
    if (count_b == 0) return;
    if (count_a == 0) {
        count_a = count_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }

    const int total = count_a + count_b;
    const float delta = mean_b - mean_a;
    m2_a += m2_b + delta * delta *
            (static_cast<float>(count_a) * static_cast<float>(count_b) /
             static_cast<float>(total));
    mean_a += delta * (static_cast<float>(count_b) /
                       static_cast<float>(total));
    count_a = total;
}

// Reduces one warp's Welford accumulators. Lane 0 holds the result.
__device__ __forceinline__ void warp_welford_reduce(
    int& count, float& mean, float& m2) {
    const unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;

    for (int offset = 16; offset > 0; offset >>= 1) {
        const int other_count = __shfl_down_sync(mask, count, offset);
        const float other_mean = __shfl_down_sync(mask, mean, offset);
        const float other_m2 = __shfl_down_sync(mask, m2, offset);
        if (lane < 32 - offset) {
            welford_merge(count, mean, m2,
                          other_count, other_mean, other_m2);
        }
    }
}

__device__ __forceinline__ float transformed_value(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    int n, int g, int group_offset,
    int channels, int channels_per_group, int spatial) {
    const int local_channel = group_offset / spatial;
    const int pixel = group_offset - local_channel * spatial;
    const int channel = g * channels_per_group + local_channel;
    const int offset = (n * channels + channel) * spatial + pixel;

    const float v = ((conv[offset] + conv_bias[channel]) + bias[channel])
                    * scale[channel];
    return 1.0f / (1.0f + expf(-v));
}

__global__ void transform_and_partial_stats_kernel(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    float* partials,
    int batch,
    int channels,
    int spatial,
    int channels_per_group,
    int groups,
    int group_elements,
    int tiles_per_group) {
    const int block = blockIdx.x;
    const int tile = block % tiles_per_group;
    const int sample_group = block / tiles_per_group;
    const int n = sample_group / groups;
    const int g = sample_group - n * groups;

    const int tile_start = tile * TILE_SIZE;
    const int valid = min(TILE_SIZE, group_elements - tile_start);

    int count = 0;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (int q = threadIdx.x; q < valid; q += blockDim.x) {
        const int group_offset = tile_start + q;
        const float z = transformed_value(
            conv, conv_bias, bias, scale, n, g, group_offset,
            channels, channels_per_group, spatial);
        welford_add(count, mean, m2, z);
    }

    warp_welford_reduce(count, mean, m2);

    __shared__ int warp_counts[WARPS];
    __shared__ float warp_means[WARPS];
    __shared__ float warp_m2s[WARPS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_counts[warp] = count;
        warp_means[warp] = mean;
        warp_m2s[warp] = m2;
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < WARPS) {
            count = warp_counts[lane];
            mean = warp_means[lane];
            m2 = warp_m2s[lane];
        } else {
            count = 0;
            mean = 0.0f;
            m2 = 0.0f;
        }

        warp_welford_reduce(count, mean, m2);

        if (lane == 0) {
            partials[block * 3 + 0] = mean;
            partials[block * 3 + 1] = m2;
            partials[block * 3 + 2] = static_cast<float>(count);
        }
    }
}

__global__ void normalize_and_write_kernel(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    const float* gamma,
    const float* beta,
    const float* partials,
    float* output,
    int batch,
    int channels,
    int spatial,
    int channels_per_group,
    int groups,
    int group_elements,
    int tiles_per_group) {
    const int block = blockIdx.x;
    const int tile = block % tiles_per_group;
    const int sample_group = block / tiles_per_group;
    const int n = sample_group / groups;
    const int g = sample_group - n * groups;

    int count = 0;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (int p = threadIdx.x; p < tiles_per_group; p += blockDim.x) {
        const int record = sample_group * tiles_per_group + p;
        const int partial_count = static_cast<int>(partials[record * 3 + 2]);
        welford_merge(count, mean, m2,
                      partial_count,
                      partials[record * 3 + 0],
                      partials[record * 3 + 1]);
    }

    warp_welford_reduce(count, mean, m2);

    __shared__ int warp_counts[WARPS];
    __shared__ float warp_means[WARPS];
    __shared__ float warp_m2s[WARPS];
    __shared__ float final_mean;
    __shared__ float final_invstd;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_counts[warp] = count;
        warp_means[warp] = mean;
        warp_m2s[warp] = m2;
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < WARPS) {
            count = warp_counts[lane];
            mean = warp_means[lane];
            m2 = warp_m2s[lane];
        } else {
            count = 0;
            mean = 0.0f;
            m2 = 0.0f;
        }

        warp_welford_reduce(count, mean, m2);

        if (lane == 0) {
            const float variance = m2 / static_cast<float>(count);
            final_mean = mean;
            final_invstd = rsqrtf(fmaxf(variance, 0.0f) + 1.0e-5f);
        }
    }
    __syncthreads();

    const int tile_start = tile * TILE_SIZE;
    const int valid = min(TILE_SIZE, group_elements - tile_start);
    for (int q = threadIdx.x; q < valid; q += blockDim.x) {
        const int group_offset = tile_start + q;
        const int local_channel = group_offset / spatial;
        const int channel = g * channels_per_group + local_channel;
        const int output_offset =
            (n * channels + channel) * spatial + group_offset % spatial;

        const float z = transformed_value(
            conv, conv_bias, bias, scale, n, g, group_offset,
            channels, channels_per_group, spatial);
        output[output_offset] =
            (z - final_mean) * final_invstd * gamma[channel] + beta[channel];
    }
}

}  // namespace

torch::Tensor fused_post(
    torch::Tensor conv,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t groups) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be FP32");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous");

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    const int group_count = static_cast<int>(groups);
    TORCH_CHECK(group_count > 0 && channels % group_count == 0,
                "channels must be divisible by groups");

    const int channels_per_group = channels / group_count;
    const int group_elements = channels_per_group * spatial;
    const int tiles_per_group = (group_elements + TILE_SIZE - 1) / TILE_SIZE;
    const int total_blocks = batch * group_count * tiles_per_group;

    auto output = torch::empty_like(conv);
    auto partials = torch::empty({total_blocks * 3}, conv.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    transform_and_partial_stats_kernel<<<total_blocks, THREADS, 0, stream>>>(
        conv.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        partials.data_ptr<float>(),
        batch,
        channels,
        spatial,
        channels_per_group,
        group_count,
        group_elements,
        tiles_per_group);

    normalize_and_write_kernel<<<total_blocks, THREADS, 0, stream>>>(
        conv.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        partials.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        channels,
        spatial,
        channels_per_group,
        group_count,
        group_elements,
        tiles_per_group);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_post_extension = load_inline(
    name="fused_conv_post_groupnorm_bias",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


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
        self.num_groups = num_groups

    def forward(self, x):
        conv_output = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_post_extension.fused_post(
            conv_output,
            self.conv.bias,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.num_groups,
        )
