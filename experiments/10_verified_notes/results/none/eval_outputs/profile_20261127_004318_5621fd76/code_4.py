import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postconv_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_postconv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = lane >> 4;
    const int sublane = lane & 15;

    constexpr int warps_per_block = 8;
    constexpr int positions_per_warp = 8;
    constexpr int iterations_per_warp = positions_per_warp / 2;
    constexpr int positions_per_block = warps_per_block * positions_per_warp;

    const float4* __restrict__ conv4 =
        reinterpret_cast<const float4*>(conv);
    const float4* __restrict__ bias4 =
        reinterpret_cast<const float4*>(bias);

    const float4 bias_value = bias4[sublane];

    #pragma unroll
    for (int i = 0; i < iterations_per_warp; ++i) {
        const int64_t q =
            static_cast<int64_t>(blockIdx.x) * positions_per_block +
            static_cast<int64_t>(warp) * positions_per_warp +
            static_cast<int64_t>(i) * 2 + group;
        if (q >= total_positions) {
            continue;
        }

        // Each 16-lane group covers all 64 channels of one position.
        const float4 conv_value = conv4[q * 16 + sublane];

        float min_value = FLT_MAX;
        const float value0 = conv_value.x + bias_value.x;
        min_value = value0 < min_value ? value0 : min_value;
        const float value1 = conv_value.y + bias_value.y;
        min_value = value1 < min_value ? value1 : min_value;
        const float value2 = conv_value.z + bias_value.z;
        min_value = value2 < min_value ? value2 : min_value;
        const float value3 = conv_value.w + bias_value.w;
        min_value = value3 < min_value ? value3 : min_value;

        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, min_value, offset);
            min_value = other < min_value ? other : min_value;
        }

        if (sublane == 0) {
            out[q] = tanhf(tanhf(min_value));
        }
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");
    TORCH_CHECK(conv.size(1) == 64, "this kernel requires 64 channels");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t total_positions = batch * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 256;
    constexpr int positions_per_block = 8 * 8;
    const int blocks = static_cast<int>(
        (total_positions + positions_per_block - 1) / positions_per_block);

    fused_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postconv = load_inline(
    name="fused_postconv_channels_last_min_tanh_vec4",
    cpp_sources=_fused_postconv_cpp,
    cuda_sources=_fused_postconv_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).to(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_postconv.fused_min_tanh_cuda(conv, self.conv.bias)
