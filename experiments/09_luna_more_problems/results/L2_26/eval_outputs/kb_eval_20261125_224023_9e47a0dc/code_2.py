import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


fused_post_cpp_source = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAContext.h>
#include <cuda_runtime_api.h>
#include <cstdint>

void fused_post_cuda_launcher(
    const float* conv,
    const float* add,
    float* output,
    int64_t numel,
    cudaStream_t stream);

torch::Tensor fused_add_hardswish(torch::Tensor conv, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat && add.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.numel() == add.numel(), "inputs must have the same number of elements");

    c10::cuda::CUDAGuard device_guard(conv.device());
    auto output = torch::empty_like(conv);

    const int64_t numel = conv.numel();
    if (numel > 0) {
        fused_post_cuda_launcher(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            output.data_ptr<float>(),
            numel,
            at::cuda::getCurrentCUDAStream().stream());
    }
    return output;
}
"""

fused_post_cuda_source = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <c10/cuda/CUDAException.h>

__global__ void fused_post_kernel(
    const float* conv,
    const float* add,
    float* output,
    int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float s = conv[i] + add[i];
        const float t = s + 3.0f;
        // Comparison-based clamp preserves NaNs, matching clamp semantics.
        const float clamped = (t < 0.0f) ? 0.0f : ((t > 6.0f) ? 6.0f : t);
        output[i] = s * (s * clamped / 6.0f);
    }
}

void fused_post_cuda_launcher(
    const float* conv,
    const float* add,
    float* output,
    int64_t numel,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    fused_post_kernel<<<blocks, threads, 0, stream>>>(conv, add, output, numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

fused_post_module = load_inline(
    name="fused_add_hardswish_cuda",
    cpp_sources=fused_post_cpp_source,
    cuda_sources=fused_post_cuda_source,
    functions=["fused_add_hardswish"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    3D transposed convolution followed by fused addition and HardSwish arithmetic.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv_output = self.conv_transpose(x)
        return fused_post_module.fused_add_hardswish(conv_output, add_input)
