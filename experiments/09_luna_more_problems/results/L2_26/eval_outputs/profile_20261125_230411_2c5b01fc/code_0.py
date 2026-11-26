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

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__global__ void fused_epilogue_kernel(
    const float4* __restrict__ conv,
    const float4* __restrict__ add,
    const float* __restrict__ bias,
    float4* __restrict__ out,
    long long nvec,
    long long tail,
    long long channels,
    long long spatial)
{
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long step = (long long)gridDim.x * blockDim.x;

    for (long long v = tid; v < nvec; v += step) {
        const float4 a = conv[v];
        const float4 b = add[v];
        const long long base = v * 4;

        const long long c0 = (base + 0) / spatial % channels;
        const long long c1 = (base + 1) / spatial % channels;
        const long long c2 = (base + 2) / spatial % channels;
        const long long c3 = (base + 3) / spatial % channels;

        float4 r;
        r.x = activate_value((a.x + bias[c0]) + b.x);
        r.y = activate_value((a.y + bias[c1]) + b.y);
        r.z = activate_value((a.z + bias[c2]) + b.z);
        r.w = activate_value((a.w + bias[c3]) + b.w);
        out[v] = r;
    }

    // Handle tensors whose element count is not divisible by four.
    const long long tail_start = nvec * 4;
    for (long long t = tid; t < tail; t += step) {
        const long long idx = tail_start + t;
        const long long channel = (idx / spatial) % channels;
        const float y = (reinterpret_cast<const float*>(conv)[idx] +
                         bias[channel]) +
                        reinterpret_cast<const float*>(add)[idx];
        reinterpret_cast<float*>(out)[idx] = activate_value(y);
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
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.numel();
    const long long channels = conv.size(1);
    const long long spatial = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels, "bias size must match output channels");

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    if (n == 0) {
        return out;
    }

    const long long nvec = n / 4;
    const long long tail = n - nvec * 4;
    constexpr int threads = 256;

    long long work = nvec > tail ? nvec : tail;
    long long blocks = (work + threads - 1) / threads;
    if (blocks > 4096) {
        blocks = 4096;
    }
    if (blocks < 1) {
        blocks = 1;
    }

    fused_epilogue_kernel<<<(int)blocks, threads, 0,
                            at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        nvec,
        tail,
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
        # Retained for parity with the original module; unused in forward.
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
