import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial) {
    return fused_epilogue_cuda(conv, add, bias, channels, spatial);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epilogue_value(
    float conv, float add, float bias) {
    float y = (conv + bias) + add;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__global__ void fused_epilogue_kernel(
    const float4* __restrict__ conv,
    const float4* __restrict__ add,
    const float* __restrict__ bias,
    float4* __restrict__ out,
    long long n,
    long long nvec,
    long long channels,
    long long spatial)
{
    long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long step = (long long)gridDim.x * blockDim.x;

    for (; v < nvec; v += step) {
        const float4 a = conv[v];
        const float4 b = add[v];
        const long long i = v * 4;

        float4 r;
        r.x = epilogue_value(a.x, b.x, bias[((i + 0) / spatial) % channels]);
        r.y = epilogue_value(a.y, b.y, bias[((i + 1) / spatial) % channels]);
        r.z = epilogue_value(a.z, b.z, bias[((i + 2) / spatial) % channels]);
        r.w = epilogue_value(a.w, b.w, bias[((i + 3) / spatial) % channels]);
        out[v] = r;
    }

    // Handle up to three elements that do not form a complete float4.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float* conv_scalar = reinterpret_cast<const float*>(conv);
        const float* add_scalar = reinterpret_cast<const float*>(add);
        float* out_scalar = reinterpret_cast<float*>(out);
        for (long long i = nvec * 4; i < n; ++i) {
            const long long c = (i / spatial) % channels;
            out_scalar[i] = epilogue_value(
                conv_scalar[i], add_scalar[i], bias[c]);
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous() &&
                bias.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");
    TORCH_CHECK(channels > 0 && spatial > 0, "invalid output dimensions");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.numel();
    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);

    const long long nvec = n / 4;
    constexpr int threads = 256;
    int blocks = static_cast<int>(
        (nvec + threads * 4LL - 1) / (threads * 4LL));
    if (blocks < 1) {
        blocks = 1;
    }

    fused_epilogue_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        n,
        nvec,
        channels,
        spatial);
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
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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

        # The convolution bias is applied in the fused CUDA epilogue.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=False,
        )

        kernel_dims = (
            (kernel_size,) * 3
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        fan_in = out_channels * math.prod(kernel_dims)
        bound = 1.0 / math.sqrt(fan_in)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        nn.init.uniform_(self.conv_bias, -bound, bound)

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        spatial = conv.shape[2] * conv.shape[3] * conv.shape[4]
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_bias, conv.shape[1], spatial
        )
