import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_affine_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor group_weight,
    torch::Tensor group_bias,
    int64_t num_groups,
    double eps);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int64_t kChunk = 2048;

__device__ __forceinline__ void reduce_pair(
    float* sums, float* sums_sq, int tid)
{
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }
}

__global__ void partial_moments_kernel(
    const float* x,
    const float* bias,
    const float* scale,
    float* partials,
    int64_t channels,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t group_size,
    int64_t num_groups,
    int64_t tiles_per_group)
{
    const int64_t block = static_cast<int64_t>(blockIdx.x);
    const int64_t group_id = block / tiles_per_group;
    const int64_t tile_id = block - group_id * tiles_per_group;
    const int64_t n = group_id / num_groups;
    const int64_t group = group_id % num_groups;
    const int64_t channel_start = group * channels_per_group;
    const int64_t x_base = n * channels * spatial + channel_start * spatial;
    const int64_t start = tile_id * kChunk;
    const int64_t candidate_end = start + kChunk;
    const int64_t end = candidate_end < group_size ? candidate_end : group_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t c = channel_start + i / spatial;
        const float v = (x[x_base + i] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        sum += y;
        sum_sq += y * y;
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    reduce_pair(sums, sums_sq, threadIdx.x);

    if (threadIdx.x == 0) {
        const int64_t out = (group_id * tiles_per_group + tile_id) * 2;
        partials[out] = sums[0];
        partials[out + 1] = sums_sq[0];
    }
}

__global__ void normalize_kernel(
    float* x,
    const float* bias,
    const float* scale,
    const float* group_weight,
    const float* group_bias,
    const float* partials,
    int64_t channels,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t group_size,
    int64_t num_groups,
    int64_t tiles_per_group,
    float eps)
{
    const int64_t block = static_cast<int64_t>(blockIdx.x);
    const int64_t group_id = block / tiles_per_group;
    const int64_t tile_id = block - group_id * tiles_per_group;
    const int64_t n = group_id / num_groups;
    const int64_t group = group_id % num_groups;
    const int64_t channel_start = group * channels_per_group;
    const int64_t x_base = n * channels * spatial + channel_start * spatial;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t t = threadIdx.x; t < tiles_per_group; t += blockDim.x) {
        const int64_t p = (group_id * tiles_per_group + t) * 2;
        sum += partials[p];
        sum_sq += partials[p + 1];
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    reduce_pair(sums, sums_sq, threadIdx.x);

    const float mean = sums[0] / static_cast<float>(group_size);
    const float variance = fmaxf(
        sums_sq[0] / static_cast<float>(group_size) - mean * mean, 0.0f);
    const float rstd = rsqrtf(variance + eps);

    const int64_t start = tile_id * kChunk;
    const int64_t candidate_end = start + kChunk;
    const int64_t end = candidate_end < group_size ? candidate_end : group_size;
    for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int64_t c = channel_start + i / spatial;
        const int64_t index = x_base + i;
        const float v = (x[index] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        x[index] = ((y - mean) * rstd) * group_weight[c] + group_bias[c];
    }
}
} // namespace

torch::Tensor fused_affine_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor group_weight,
    torch::Tensor group_bias,
    int64_t num_groups,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && bias.is_cuda() && scale.is_cuda() &&
                group_weight.is_cuda() && group_bias.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == bias.device() && x.device() == scale.device() &&
                x.device() == group_weight.device() &&
                x.device() == group_bias.device(),
                "All inputs must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                scale.scalar_type() == at::kFloat &&
                group_weight.scalar_type() == at::kFloat &&
                group_bias.scalar_type() == at::kFloat,
                "All inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous() &&
                scale.is_contiguous() && group_weight.is_contiguous() &&
                group_bias.is_contiguous(),
                "All inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D NCHW tensor");

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    TORCH_CHECK(num_groups > 0 && channels % num_groups == 0,
                "num_groups must divide the channel count");
    TORCH_CHECK(bias.numel() == channels && scale.numel() == channels &&
                group_weight.numel() == channels &&
                group_bias.numel() == channels,
                "All affine parameters must contain one value per channel");

    const int64_t channels_per_group = channels / num_groups;
    const int64_t group_size = channels_per_group * spatial;
    const int64_t tiles_per_group = (group_size + kChunk - 1) / kChunk;
    const int64_t total_groups = batch * num_groups;
    const int64_t total_blocks = total_groups * tiles_per_group;

    c10::cuda::CUDAGuard device_guard(x.device());
    auto partials = at::empty({total_groups * tiles_per_group * 2}, x.options());
    const dim3 grid(static_cast<unsigned int>(total_blocks));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    partial_moments_kernel<<<grid, kThreads, 0, stream>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(),
        partials.data_ptr<float>(), channels, spatial, channels_per_group,
        group_size, num_groups, tiles_per_group);

    normalize_kernel<<<grid, kThreads, 0, stream>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(),
        group_weight.data_ptr<float>(), group_bias.data_ptr<float>(),
        partials.data_ptr<float>(), channels, spatial, channels_per_group,
        group_size, num_groups, tiles_per_group, static_cast<float>(eps));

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
