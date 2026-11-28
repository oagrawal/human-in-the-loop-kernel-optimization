import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ void accumulate_value(
    float v,
    float& local_min,
    int& has_nan)
{
    if (isnan(v)) {
        has_nan = 1;
    } else if (v < local_min) {
        local_min = v;
    }
}

// Encode non-NaN IEEE float values as unsigned integers with the same ordering.
__device__ __forceinline__ unsigned int float_to_ordered_uint(float v)
{
    const unsigned int bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_uint_to_float(unsigned int key)
{
    const unsigned int bits =
        (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    return __uint_as_float(bits);
}

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int total,
    int channels)
{
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pixel = blockIdx.x * (blockDim.x >> 5) + warp_in_block;

    if (pixel >= total) {
        return;
    }

    float local_min = INFINITY;
    int has_nan = 0;
    const float* pixel_data =
        conv_out + static_cast<long long>(pixel) * channels;

    if ((channels & 3) == 0) {
        for (int c = lane * 4; c < channels; c += 128) {
            const float4 x = *reinterpret_cast<const float4*>(pixel_data + c);
            const float4 b = *reinterpret_cast<const float4*>(bias + c);

            accumulate_value(x.x + b.x, local_min, has_nan);
            accumulate_value(x.y + b.y, local_min, has_nan);
            accumulate_value(x.z + b.z, local_min, has_nan);
            accumulate_value(x.w + b.w, local_min, has_nan);
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            accumulate_value(pixel_data[c] + bias[c], local_min, has_nan);
        }
    }

    const unsigned int key = float_to_ordered_uint(local_min);
    const unsigned int min_key = __reduce_min_sync(0xffffffffu, key);
    const int warp_has_nan = __any_sync(0xffffffffu, has_nan != 0);

    if (lane == 0) {
        const float min_val =
            warp_has_nan ? nanf("") : ordered_uint_to_float(min_key);
        output[pixel] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias)
{
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat,
                "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv_out must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int n = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int total = n * height * width;
    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    c10::cuda::CUDAGuard device_guard(conv_out.device());
    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = (total + warps_per_block - 1) / warps_per_block;

    fused_post_nhwc_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_nhwc_redux",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        conv_out = conv_out.contiguous(memory_format=torch.channels_last)
        return _fused_post_module.fused_post(conv_out, self.conv.bias)
