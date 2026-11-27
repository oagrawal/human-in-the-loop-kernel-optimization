import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>

__device__ __forceinline__ unsigned int float_to_ordered_uint(float x) {
    const unsigned int bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_uint_to_float(unsigned int key) {
    const unsigned int bits =
        (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    return __uint_as_float(bits);
}

__global__ void bias_min_tanh_nhwc_redux_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK + warp;

    if (pixel >= total) {
        return;
    }

    float value = FLT_MAX;
    const long long base = pixel * channels;

    if ((channels & 3) == 0) {
        const int groups = channels / 4;
        const float4* conv4 = reinterpret_cast<const float4*>(conv + base);
        const float4* bias4 = reinterpret_cast<const float4*>(bias);

        for (int group = lane; group < groups; group += 32) {
            const float4 cv = conv4[group];
            const float4 bv = bias4[group];

            float local_min = fminf(cv.x + bv.x, cv.y + bv.y);
            local_min = fminf(local_min, cv.z + bv.z);
            local_min = fminf(local_min, cv.w + bv.w);
            value = fminf(value, local_min);
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            value = fminf(value, conv[base + c] + bias[c]);
        }
    }

    const unsigned int key = float_to_ordered_uint(value);
    const unsigned int min_key = __reduce_min_sync(0xffffffffu, key);

    if (lane == 0) {
        const float min_value = ordered_uint_to_float(min_key);
        out[pixel] = tanhf(tanhf(min_value));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must be four-dimensional");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    bias_min_tanh_nhwc_redux_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_redux_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
