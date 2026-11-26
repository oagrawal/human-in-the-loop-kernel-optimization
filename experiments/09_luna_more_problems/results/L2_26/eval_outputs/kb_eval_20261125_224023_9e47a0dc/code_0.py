import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(torch::Tensor conv, torch::Tensor add);

torch::Tensor fused_epilogue(torch::Tensor conv, torch::Tensor add) {
    return fused_epilogue_cuda(conv, add);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_epilogue_kernel(
    const float4* __restrict__ conv,
    const float4* __restrict__ add,
    float4* __restrict__ out,
    long long nvec)
{
    long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long step = (long long)gridDim.x * blockDim.x;

    for (; v < nvec; v += step) {
        const float4 a = conv[v];
        const float4 b = add[v];
        float4 r;

        float y = a.x + b.x;
        float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.x = y * (h * (1.0f / 6.0f));

        y = a.y + b.y;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.y = y * (h * (1.0f / 6.0f));

        y = a.z + b.z;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.z = y * (h * (1.0f / 6.0f));

        y = a.w + b.w;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.w = y * (h * (1.0f / 6.0f));

        out[v] = r;
    }
}

torch::Tensor fused_epilogue_cuda(torch::Tensor conv, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat && add.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.numel();
    TORCH_CHECK(n % 4 == 0, "element count must be divisible by 4");

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    const long long nvec = n / 4;
    constexpr int threads = 256;
    const int blocks = (int)((nvec + threads * 4 - 1) / (threads * 4));

    fused_epilogue_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        nvec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_fused_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
    verbose=False,
)


class ModelNew(nn.Module):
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
        # Retained for parity with the original module; it is unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        return _fused_epilogue.fused_epilogue(conv, add_input)
