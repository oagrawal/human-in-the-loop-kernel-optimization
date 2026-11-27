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
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void fused_min_tanh_kernel(
    const __half* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t spatial_size,
    int channels) {
    const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= total_positions) {
        return;
    }

    const int64_t batch = q / spatial_size;
    const int64_t spatial = q - batch * spatial_size;
    const int64_t batch_offset = batch * channels * spatial_size;

    float min_value = __half2float(conv[batch_offset + spatial]) + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            __half2float(conv[batch_offset + static_cast<int64_t>(c) * spatial_size + spatial])
            + bias[c];
        min_value = value < min_value ? value : min_value;
    }

    out[q] = tanhf(tanhf(min_value));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kHalf, "conv must be float16");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto out = torch::empty(
        {batch, 1, height, width},
        conv.options().dtype(torch::kFloat32));

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);
    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(conv.data_ptr<at::Half>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        spatial_size,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postconv = load_inline(
    name="fused_postconv_min_tanh_fp16",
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x_half = x.to(dtype=torch.float16)
        weight_half = self.conv.weight.to(dtype=torch.float16)
        conv = F.conv2d(
            x_half,
            weight_half,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_postconv.fused_min_tanh_cuda(conv, self.conv.bias)


def get_inputs():
    batch_size = 128
    in_channels = 16
    height = width = 256
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [16, 64, 3]
