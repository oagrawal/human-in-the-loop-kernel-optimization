import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post_nchw(torch::Tensor conv_out, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void fused_post_nchw_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int channels,
    int64_t spatial_size)
{
    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * blockDim.x
                        + threadIdx.x;
    if (pixel >= total_pixels) {
        return;
    }

    const int64_t batch = pixel / spatial_size;
    const int64_t spatial = pixel - batch * spatial_size;
    const int64_t batch_base =
        batch * static_cast<int64_t>(channels) * spatial_size;

    float min_val = INFINITY;
    bool has_nan = false;

    // Neighboring lanes access neighboring spatial positions for each channel.
    for (int c = 0; c < channels; ++c) {
        const float v = conv_out[
            batch_base + static_cast<int64_t>(c) * spatial_size + spatial
        ] + bias[c];

        if (isnan(v)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, v);
        }
    }

    if (has_nan) {
        min_val = NAN;
    }
    output[pixel] = tanhf(tanhf(min_val));
}

torch::Tensor fused_post_nchw(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(conv_out.is_contiguous(), "conv_out must be contiguous NCHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int64_t n = conv_out.size(0);
    const int channels = static_cast<int>(conv_out.size(1));
    const int64_t height = conv_out.size(2);
    const int64_t width = conv_out.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_pixels = n * spatial_size;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    constexpr int threads = 128;
    const int blocks = static_cast<int>((total_pixels + threads - 1) / threads);
    fused_post_nchw_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_nchw_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post_nchw"],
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

    def forward(self, x):
        # Keep the convolution in NCHW layout to avoid channels-last conversion.
        x = x.contiguous()
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_post_module.fused_post_nchw(conv_out, self.conv.bias)
