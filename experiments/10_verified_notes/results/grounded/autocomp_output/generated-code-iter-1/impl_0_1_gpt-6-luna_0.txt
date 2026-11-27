import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_postprocess_cuda(
    torch::Tensor conv_output,
    torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ conv_output,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t spatial_size,
    int channels) {
    const int64_t spatial_pos =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t batch_idx = blockIdx.y;

    if (spatial_pos >= spatial_size) {
        return;
    }

    const int64_t batch_base =
        batch_idx * static_cast<int64_t>(channels) * spatial_size;

    float min_value = CUDART_INF_F;
    #pragma unroll 4
    for (int c = 0; c < channels; ++c) {
        const float value =
            conv_output[batch_base + static_cast<int64_t>(c) * spatial_size
                        + spatial_pos] + bias[c];
        min_value = fminf(min_value, value);
    }

    output[batch_idx * spatial_size + spatial_pos] =
        tanhf(tanhf(min_value));
}

torch::Tensor fused_postprocess_cuda(
    torch::Tensor conv_output,
    torch::Tensor bias) {
    TORCH_CHECK(conv_output.is_cuda(), "conv_output must be CUDA");
    TORCH_CHECK(bias.is_cuda(), "bias must be CUDA");
    TORCH_CHECK(conv_output.scalar_type() == torch::kFloat32,
                "conv_output must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "bias must be float32");
    TORCH_CHECK(conv_output.is_contiguous(),
                "conv_output must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv_output.dim() == 4, "conv_output must be NCHW");

    c10::cuda::CUDAGuard device_guard(conv_output.device());

    const int64_t batch = conv_output.size(0);
    const int channels = static_cast<int>(conv_output.size(1));
    const int64_t height = conv_output.size(2);
    const int64_t width = conv_output.size(3);
    const int64_t spatial_size = height * width;

    auto output = torch::empty(
        {batch, 1, height, width}, conv_output.options());

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + threads - 1) / threads),
        static_cast<unsigned int>(batch));

    fused_postprocess_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        spatial_size,
        channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


_fused_ops = load_inline(
    name="modelnew_fused_bias_min_tanh",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_output = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_ops.fused_postprocess_cuda(conv_output, self.conv.bias)
