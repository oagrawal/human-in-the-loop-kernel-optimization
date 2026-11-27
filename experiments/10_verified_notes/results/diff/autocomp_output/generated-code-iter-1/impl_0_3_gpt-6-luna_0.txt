import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_postprocess_cpp = r"""
#include <torch/extension.h>

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int spatial) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (p >= spatial) {
        return;
    }

    const int64_t base = (static_cast<int64_t>(n) * channels) * spatial + p;
    float minimum = conv[base] + bias[0];

    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value = conv[base + static_cast<int64_t>(c) * spatial] + bias[c];
        if (value < minimum) {
            minimum = value;
        }
    }

    out[static_cast<int64_t>(n) * spatial + p] = tanhf(tanhf(minimum));
}

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv.device());

    const int n = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    auto out = torch::empty({n, 1, height, width}, conv.options());
    constexpr int threads = 256;
    const dim3 blocks((spatial + threads - 1) / threads, n);

    reduce_bias_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_postprocess_module = load_inline(
    name="conv_min_tanh_fused",
    cpp_sources=_postprocess_cpp,
    cuda_sources=_postprocess_cuda,
    functions=["postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by a channel-wise minimum and two tanh operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _postprocess_module.postprocess_cuda(conv_out, self.conv.bias)
