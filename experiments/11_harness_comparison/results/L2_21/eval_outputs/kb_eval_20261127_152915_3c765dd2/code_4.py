import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_groupnorm_affine_sigmoid_cuda(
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
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float block_sum(float value, float* scratch)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }

    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        const int num_warps = (blockDim.x + 31) >> 5;
        value = lane < num_warps ? scratch[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
        if (lane == 0) {
            scratch[0] = value;
        }
    }
    __syncthreads();

    return scratch[0];
}

__global__ void fused_groupnorm_affine_sigmoid_kernel(
    float* x,
    const float* bias,
    const float* scale,
    const float* norm_weight,
    const float* norm_bias,
    int64_t spatial,
    int64_t channels,
    int64_t channels_per_group,
    int64_t group_size,
    int64_t num_groups,
    float eps)
{
    __shared__ float scratch[32];

    const int64_t group_id = blockIdx.x;
    const int64_t n = group_id / num_groups;
    const int64_t group = group_id % num_groups;
    const int64_t first_channel = group * channels_per_group;
    const int64_t base = n * channels * spatial;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute the moments of sigmoid((x + bias) * scale).
    for (int64_t j = threadIdx.x; j < group_size; j += blockDim.x) {
        const int64_t channel_in_group = j / spatial;
        const int64_t c = first_channel + channel_in_group;
        const int64_t offset = base + c * spatial + (j % spatial);

        const float v = (x[offset] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        sum += y;
        sum_sq += y * y;
    }

    const float mean =
        block_sum(sum, scratch) / static_cast<float>(group_size);
    const float mean_sq =
        block_sum(sum_sq, scratch) / static_cast<float>(group_size);
    const float variance = fmaxf(mean_sq - mean * mean, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    // Recompute the transformed values and write normalized output in place.
    for (int64_t j = threadIdx.x; j < group_size; j += blockDim.x) {
        const int64_t channel_in_group = j / spatial;
        const int64_t c = first_channel + channel_in_group;
        const int64_t offset = base + c * spatial + (j % spatial);

        const float v = (x[offset] + bias[c]) * scale[c];
        const float y = 1.0f / (1.0f + expf(-v));
        x[offset] = (y - mean) * inv_std * norm_weight[c] + norm_bias[c];
    }
}

torch::Tensor fused_groupnorm_affine_sigmoid_cuda(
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
                x.device() == norm_weight.device() && x.device() == norm_bias.device(),
                "all inputs must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                scale.scalar_type() == at::kFloat &&
                norm_weight.scalar_type() == at::kFloat &&
                norm_bias.scalar_type() == at::kFloat,
                "all inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous() && scale.is_contiguous() &&
                norm_weight.is_contiguous() && norm_bias.is_contiguous(),
                "all inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D NCHW tensor");

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);

    TORCH_CHECK(num_groups > 0 && channels % num_groups == 0,
                "channels must be divisible by num_groups");
    TORCH_CHECK(bias.numel() == channels && scale.numel() == channels &&
                norm_weight.numel() == channels && norm_bias.numel() == channels,
                "affine parameters must contain one value per channel");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t channels_per_group = channels / num_groups;
    const int64_t group_size = channels_per_group * spatial;
    constexpr int threads = 256;
    const int64_t num_blocks = batch * num_groups;

    fused_groupnorm_affine_sigmoid_kernel<<<
        static_cast<unsigned int>(num_blocks),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            scale.data_ptr<float>(),
            norm_weight.data_ptr<float>(),
            norm_bias.data_ptr<float>(),
            spatial,
            channels,
            channels_per_group,
            group_size,
            num_groups,
            static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x;
}
"""

_fused_ops = load_inline(
    name="modelnew_fused_groupnorm_affine_sigmoid",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_groupnorm_affine_sigmoid_cuda"],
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
        return _fused_ops.fused_groupnorm_affine_sigmoid_cuda(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
