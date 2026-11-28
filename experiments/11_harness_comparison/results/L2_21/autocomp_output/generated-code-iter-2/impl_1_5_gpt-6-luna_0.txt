import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_affine_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor norm_weight,
    torch::Tensor norm_bias,
    int64_t num_groups,
    double eps);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

constexpr int kThreads = 256;

// Combine two Welford accumulators (mean, M2, count).
__device__ __forceinline__ void combine_welford(
    float mean_a, float m2_a, int64_t count_a,
    float mean_b, float m2_b, int64_t count_b,
    float& mean_out, float& m2_out, int64_t& count_out)
{
    if (count_a == 0) {
        mean_out = mean_b;
        m2_out = m2_b;
        count_out = count_b;
    } else if (count_b == 0) {
        mean_out = mean_a;
        m2_out = m2_a;
        count_out = count_a;
    } else {
        count_out = count_a + count_b;
        const float delta = mean_b - mean_a;
        const float ratio = static_cast<float>(count_b) /
                            static_cast<float>(count_out);
        mean_out = mean_a + delta * ratio;
        m2_out = m2_a + m2_b +
                 delta * delta *
                 (static_cast<float>(count_a) *
                  static_cast<float>(count_b) /
                  static_cast<float>(count_out));
    }
}

__global__ void transform_and_partial_stats_kernel(
    float* x,
    const float* channel_bias,
    const float* channel_scale,
    float* partial_stats,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t group_size,
    int64_t num_groups,
    int64_t tiles_per_group)
{
    __shared__ float means[kThreads];
    __shared__ float m2s[kThreads];
    __shared__ int64_t counts[kThreads];

    const int tid = threadIdx.x;
    const int64_t tile_id = blockIdx.x;
    const int64_t group_id = tile_id / tiles_per_group;
    const int64_t tile_in_group = tile_id % tiles_per_group;
    const int64_t local = tile_in_group * kThreads + tid;

    float value = 0.0f;
    int64_t count = 0;
    if (local < group_size) {
        const int64_t group_channel =
            (group_id % num_groups) * channels_per_group;
        const int64_t channel = group_channel + local / spatial;
        const int64_t index = group_id * group_size + local;

        const float v = (x[index] + channel_bias[channel]) * channel_scale[channel];
        value = 1.0f / (1.0f + expf(-v));
        x[index] = value;
        count = 1;
    }

    means[tid] = value;
    m2s[tid] = 0.0f;
    counts[tid] = count;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mean_out, m2_out;
            int64_t count_out;
            combine_welford(
                means[tid], m2s[tid], counts[tid],
                means[tid + stride], m2s[tid + stride], counts[tid + stride],
                mean_out, m2_out, count_out);
            means[tid] = mean_out;
            m2s[tid] = m2_out;
            counts[tid] = count_out;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t out = tile_id * 2;
        partial_stats[out] = means[0];
        partial_stats[out + 1] = m2s[0];
    }
}

__global__ void reduce_group_stats_kernel(
    const float* partial_stats,
    float* group_stats,
    int64_t group_size,
    int64_t tiles_per_group,
    float eps)
{
    __shared__ float means[kThreads];
    __shared__ float m2s[kThreads];
    __shared__ int64_t counts[kThreads];

    const int tid = threadIdx.x;
    const int64_t group_id = blockIdx.x;

    float mean = 0.0f;
    float m2 = 0.0f;
    int64_t count = 0;

    for (int64_t tile = tid; tile < tiles_per_group; tile += kThreads) {
        const int64_t tile_start = tile * kThreads;
        const int64_t tile_count =
            min(static_cast<int64_t>(kThreads), group_size - tile_start);
        const int64_t index = (group_id * tiles_per_group + tile) * 2;

        float mean_out, m2_out;
        int64_t count_out;
        combine_welford(
            mean, m2, count,
            partial_stats[index], partial_stats[index + 1], tile_count,
            mean_out, m2_out, count_out);
        mean = mean_out;
        m2 = m2_out;
        count = count_out;
    }

    means[tid] = mean;
    m2s[tid] = m2;
    counts[tid] = count;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float mean_out, m2_out;
            int64_t count_out;
            combine_welford(
                means[tid], m2s[tid], counts[tid],
                means[tid + stride], m2s[tid + stride], counts[tid + stride],
                mean_out, m2_out, count_out);
            means[tid] = mean_out;
            m2s[tid] = m2_out;
            counts[tid] = count_out;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float variance =
            fmaxf(m2s[0] / static_cast<float>(group_size), 0.0f);
        group_stats[group_id * 2] = means[0];
        group_stats[group_id * 2 + 1] = rsqrtf(variance + eps);
    }
}

__global__ void normalize_kernel(
    float* x,
    const float* group_stats,
    const float* norm_weight,
    const float* norm_bias,
    int64_t total,
    int64_t spatial,
    int64_t channels,
    int64_t group_size)
{
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < total) {
        const int64_t group_id = i / group_size;
        const int64_t channel = (i / spatial) % channels;
        const float mean = group_stats[group_id * 2];
        const float inv_std = group_stats[group_id * 2 + 1];
        x[i] = (x[i] - mean) * inv_std * norm_weight[channel] +
               norm_bias[channel];
    }
}

torch::Tensor fused_affine_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor norm_weight,
    torch::Tensor norm_bias,
    int64_t num_groups,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && bias.is_cuda() && scale.is_cuda() &&
                norm_weight.is_cuda() && norm_bias.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == bias.device() && x.device() == scale.device() &&
                x.device() == norm_weight.device() &&
                x.device() == norm_bias.device(),
                "all inputs must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                scale.scalar_type() == at::kFloat &&
                norm_weight.scalar_type() == at::kFloat &&
                norm_bias.scalar_type() == at::kFloat,
                "all inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous() &&
                scale.is_contiguous() && norm_weight.is_contiguous() &&
                norm_bias.is_contiguous(),
                "all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D NCHW tensor");

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    TORCH_CHECK(spatial > 0, "spatial dimensions must be non-empty");
    TORCH_CHECK(num_groups > 0 && channels % num_groups == 0,
                "num_groups must divide the channel count");
    TORCH_CHECK(bias.numel() == channels && scale.numel() == channels &&
                norm_weight.numel() == channels &&
                norm_bias.numel() == channels,
                "all channel parameters must have one value per channel");

    const int64_t channels_per_group = channels / num_groups;
    const int64_t group_size = channels_per_group * spatial;
    const int64_t group_count = batch * num_groups;
    const int64_t tiles_per_group =
        (group_size + kThreads - 1) / kThreads;
    const int64_t total = x.numel();

    c10::cuda::CUDAGuard device_guard(x.device());
    auto partial_stats = at::empty({group_count, tiles_per_group, 2}, x.options());
    auto group_stats = at::empty({group_count, 2}, x.options());
    const auto stream = at::cuda::getCurrentCUDAStream();

    transform_and_partial_stats_kernel<<<
        static_cast<unsigned int>(group_count * tiles_per_group),
        kThreads, 0, stream>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            scale.data_ptr<float>(),
            partial_stats.data_ptr<float>(),
            spatial,
            channels_per_group,
            group_size,
            num_groups,
            tiles_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    reduce_group_stats_kernel<<<
        static_cast<unsigned int>(group_count),
        kThreads, 0, stream>>>(
            partial_stats.data_ptr<float>(),
            group_stats.data_ptr<float>(),
            group_size,
            tiles_per_group,
            static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    normalize_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1) / kThreads),
        kThreads, 0, stream>>>(
            x.data_ptr<float>(),
            group_stats.data_ptr<float>(),
            norm_weight.data_ptr<float>(),
            norm_bias.data_ptr<float>(),
            total,
            spatial,
            channels,
            group_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return x;
}
"""

_fused_ops = load_inline(
    name="modelnew_fused_affine_group_norm",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_affine_group_norm_cuda"],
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

    def forward(self, x):
        x = self.conv(x)
        return _fused_ops.fused_affine_group_norm_cuda(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
