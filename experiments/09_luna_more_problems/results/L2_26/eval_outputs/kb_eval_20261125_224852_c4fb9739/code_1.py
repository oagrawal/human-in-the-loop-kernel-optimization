import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    return fused_epilogue_cuda(conv, add, bias);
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
    const float* __restrict__ bias,
    float4* __restrict__ out,
    long long nvec,
    long long channels,
    long long spatial_volume)
{
    long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long step = (long long)gridDim.x * blockDim.x;

    for (; v < nvec; v += step) {
        const float4 a = conv[v];
        const float4 b = add[v];
        const long long base = v * 4;
        float4 r;

        long long i = base;
        float y = a.x + bias[(i / spatial_volume) % channels];
        y = y + b.x;
        float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.x = y * (h * (1.0f / 6.0f));

        i = base + 1;
        y = a.y + bias[(i / spatial_volume) % channels];
        y = y + b.y;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.y = y * (h * (1.0f / 6.0f));

        i = base + 2;
        y = a.z + bias[(i / spatial_volume) % channels];
        y = y + b.z;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.z = y * (h * (1.0f / 6.0f));

        i = base + 3;
        y = a.w + bias[(i / spatial_volume) % channels];
        y = y + b.w;
        h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        r.w = y * (h * (1.0f / 6.0f));

        out[v] = r;
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous() &&
                bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long channels = conv.size(1);
    const long long spatial_volume = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels, "bias size must match channel count");

    const long long n = conv.numel();
    TORCH_CHECK(n % 4 == 0, "element count must be divisible by 4");

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    const long long nvec = n / 4;
    if (nvec == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = (int)((nvec + threads * 4 - 1) / (threads * 4));

    fused_epilogue_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        nvec,
        channels,
        spatial_volume);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_fused_bias_epilogue",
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
        conv = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
