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
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float transformed_value(
    const float* __restrict__ conv,
    const float* __restrict__ conv_bias,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    int n,
    int g,
    int group_offset,
    int channels,
    int channels_per_group,
    int spatial) {
    const int local_channel = group_offset / spatial;
    const int pixel = group_offset - local_channel * spatial;
    const int channel = g * channels_per_group + local_channel;
    const int offset = (n * channels + channel) * spatial + pixel;

    const float v =
        ((conv[offset] + conv_bias[channel]) + bias[channel]) * scale[channel];
    return 1.0f / (1.0f + expf(-v));
}

__global__ void fused_group_post_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ conv_bias,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int channels,
    int spatial,
    int channels_per_group,
    int groups,
    int group_elements) {
    const int sample_group = blockIdx.x;
    const int n = sample_group / groups;
    const int g = sample_group - n * groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int q = threadIdx.x; q < group_elements; q += blockDim.x) {
        const float z = transformed_value(
            conv, conv_bias, bias, scale,
            n, g, q, channels, channels_per_group, spatial);
        sum += z;
        sum_sq += z * z;
    }

    __shared__ float sums[THREADS];
    __shared__ float sums_sq[THREADS];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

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
        const float inv_count = 1.0f / static_cast<float>(group_elements);
        const float mean = sums[0] * inv_count;
        const float variance =
            fmaxf(sums_sq[0] * inv_count - mean * mean, 0.0f);
        mean_shared = mean;
        inv_std_shared = rsqrtf(variance + 1.0e-5f);
    }
    __syncthreads();

    for (int q = threadIdx.x; q < group_elements; q += blockDim.x) {
        const int local_channel = q / spatial;
        const int pixel = q - local_channel * spatial;
        const int channel = g * channels_per_group + local_channel;
        const int offset = (n * channels + channel) * spatial + pixel;

        const float z = transformed_value(
            conv, conv_bias, bias, scale,
            n, g, q, channels, channels_per_group, spatial);
        output[offset] =
            (z - mean_shared) * inv_std_shared * gamma[channel] + beta[channel];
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
    const int spatial =
        static_cast<int>(conv.size(2) * conv.size(3));
    const int group_count = static_cast<int>(groups);

    TORCH_CHECK(
        group_count > 0 && channels % group_count == 0,
        "channels must be divisible by groups");

    const int channels_per_group = channels / group_count;
    const int group_elements = channels_per_group * spatial;

    auto output = torch::empty_like(conv);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_group_post_kernel<<<batch * group_count, THREADS, 0, stream>>>(
        conv.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial,
        channels_per_group,
        group_count,
        group_elements);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_post_extension = load_inline(
    name="fused_conv_post_groupnorm_single_kernel",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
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
        torch.backends.cudnn.allow_tf32 = True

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
