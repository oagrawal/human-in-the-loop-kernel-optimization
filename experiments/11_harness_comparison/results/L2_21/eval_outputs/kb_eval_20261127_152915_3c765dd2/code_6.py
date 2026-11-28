import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_affine_sigmoid_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int64_t num_groups,
    double eps);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void affine_group_stats_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    float* __restrict__ means,
    float* __restrict__ inv_stds,
    int64_t channels,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t num_groups,
    float eps)
{
    const int64_t group_plane = static_cast<int64_t>(blockIdx.x);
    const int64_t n = group_plane / num_groups;
    const int64_t g = group_plane % num_groups;
    const int64_t group_size = channels_per_group * spatial;
    const int64_t base =
        n * channels * spatial + g * channels_per_group * spatial;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const int64_t c = g * channels_per_group + i / spatial;
        const float v = (x[base + i] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        sum += y;
        sum_sq += y * y;
    }

    __shared__ float sums[256];
    __shared__ float sums_sq[256];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float count = static_cast<float>(group_size);
        const float mean = sums[0] / count;
        const float variance = fmaxf(sums_sq[0] / count - mean * mean, 0.0f);
        means[group_plane] = mean;
        inv_stds[group_plane] = rsqrtf(variance + eps);
    }
}

__global__ void affine_group_norm_output_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    const float* __restrict__ gn_weight,
    const float* __restrict__ gn_bias,
    const float* __restrict__ means,
    const float* __restrict__ inv_stds,
    float* __restrict__ output,
    int64_t total,
    int64_t channels,
    int64_t spatial,
    int64_t channels_per_group,
    int64_t num_groups)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < total) {
        const int64_t plane_size = channels * spatial;
        const int64_t n = idx / plane_size;
        const int64_t rem = idx - n * plane_size;
        const int64_t c = rem / spatial;
        const int64_t group_plane = n * num_groups + c / channels_per_group;

        const float v = (x[idx] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        const float normalized = (y - means[group_plane]) * inv_stds[group_plane];
        output[idx] = normalized * gn_weight[c] + gn_bias[c];
    }
}

torch::Tensor fused_affine_sigmoid_group_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int64_t num_groups,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && bias.is_cuda() && scale.is_cuda() &&
                gn_weight.is_cuda() && gn_bias.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == bias.device() && x.device() == scale.device() &&
                x.device() == gn_weight.device() && x.device() == gn_bias.device(),
                "all inputs must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                scale.scalar_type() == at::kFloat &&
                gn_weight.scalar_type() == at::kFloat &&
                gn_bias.scalar_type() == at::kFloat,
                "all inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous() &&
                scale.is_contiguous() && gn_weight.is_contiguous() &&
                gn_bias.is_contiguous(),
                "all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D NCHW tensor");

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);

    TORCH_CHECK(num_groups > 0 && channels % num_groups == 0,
                "num_groups must divide channels");
    TORCH_CHECK(bias.numel() == channels && scale.numel() == channels &&
                gn_weight.numel() == channels && gn_bias.numel() == channels,
                "all channel parameters must contain one value per channel");

    c10::cuda::CUDAGuard device_guard(x.device());

    auto output = at::empty_like(x);
    const int64_t channels_per_group = channels / num_groups;
    const int64_t group_planes = batch * num_groups;
    const int64_t total = batch * channels * spatial;
    auto stats = at::empty({2 * group_planes}, x.options());
    float* stats_ptr = stats.data_ptr<float>();

    constexpr int threads = 256;
    affine_group_stats_kernel<<<
        static_cast<unsigned int>(group_planes),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            scale.data_ptr<float>(),
            stats_ptr,
            stats_ptr + group_planes,
            channels,
            spatial,
            channels_per_group,
            num_groups,
            static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t output_blocks = (total + threads - 1) / threads;
    affine_group_norm_output_kernel<<<
        static_cast<unsigned int>(output_blocks),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            scale.data_ptr<float>(),
            gn_weight.data_ptr<float>(),
            gn_bias.data_ptr<float>(),
            stats_ptr,
            stats_ptr + group_planes,
            output.data_ptr<float>(),
            total,
            channels,
            spatial,
            channels_per_group,
            num_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_ops = load_inline(
    name="modelnew_fused_affine_sigmoid_group_norm",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_affine_sigmoid_group_norm_cuda"],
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
        return _fused_ops.fused_affine_sigmoid_group_norm_cuda(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
