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

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int total_pixels,
    int channels)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int pixel = blockIdx.x * 8 + warp;

    if (pixel >= total_pixels) {
        return;
    }

    float local_min = INFINITY;
    bool saw_nan = false;

    // Each warp reduces the channel values for one pixel.
    for (int c = lane; c < channels; c += 32) {
        const float value = conv_out[
            static_cast<long long>(pixel) * channels + c] + bias[c];

        if (isnan(value)) {
            saw_nan = true;
        } else {
            local_min = fminf(local_min, value);
        }
    }

    const unsigned mask = 0xffffffffu;
    const int any_nan = __ballot_sync(mask, saw_nan);

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        local_min = fminf(local_min, other);
    }

    if (lane == 0) {
        const float min_value = any_nan ? NAN : local_min;
        output[pixel] = tanhf(tanhf(min_value));
    }
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat,
                "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv_out must be channels-last");

    const int n = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    const int total_pixels = n * height * width;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    c10::cuda::CUDAGuard device_guard(conv_out.device());
    constexpr int threads = 256;  // 8 warps per block
    const int blocks = (total_pixels + 7) / 8;

    fused_post_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_channels_last",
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
        self.conv.weight.data = self.conv.weight.data.contiguous(
            memory_format=torch.channels_last
        )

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
        return _fused_post_module.fused_post(conv_out, self.conv.bias)
