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

__device__ __forceinline__ float apply_epilogue(
    float conv_value,
    float add_value,
    float bias_value)
{
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__global__ void fused_epilogue_kernel(
    const float4* __restrict__ conv,
    const float4* __restrict__ add,
    const float* __restrict__ bias,
    float4* __restrict__ out,
    long long nvec,
    long long n,
    long long channels,
    long long spatial_size)
{
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long step = (long long)gridDim.x * blockDim.x;

    for (long long v = tid; v < nvec; v += step) {
        const float4 a = conv[v];
        const float4 b = add[v];
        const long long base = v * 4;
        const long long spatial_pos = base % spatial_size;
        float4 r;

        // Most vectors stay within one channel's spatial region.
        if (spatial_pos + 3 < spatial_size) {
            const long long c = (base / spatial_size) % channels;
            const float bias_value = bias[c];
            r.x = apply_epilogue(a.x, b.x, bias_value);
            r.y = apply_epilogue(a.y, b.y, bias_value);
            r.z = apply_epilogue(a.z, b.z, bias_value);
            r.w = apply_epilogue(a.w, b.w, bias_value);
        } else {
            const long long c0 = (base / spatial_size) % channels;
            const long long c1 = ((base + 1) / spatial_size) % channels;
            const long long c2 = ((base + 2) / spatial_size) % channels;
            const long long c3 = ((base + 3) / spatial_size) % channels;
            r.x = apply_epilogue(a.x, b.x, bias[c0]);
            r.y = apply_epilogue(a.y, b.y, bias[c1]);
            r.z = apply_epilogue(a.z, b.z, bias[c2]);
            r.w = apply_epilogue(a.w, b.w, bias[c3]);
        }
        out[v] = r;
    }

    // Handle a possible tail when the number of elements is not divisible by 4.
    float* out_scalar = reinterpret_cast<float*>(out);
    const float* conv_scalar = reinterpret_cast<const float*>(conv);
    const float* add_scalar = reinterpret_cast<const float*>(add);
    for (long long i = nvec * 4 + tid; i < n; i += step) {
        const long long c = (i / spatial_size) % channels;
        out_scalar[i] = apply_epilogue(conv_scalar[i], add_scalar[i], bias[c]);
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias)
{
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
    TORCH_CHECK(conv.dim() == 5, "conv output must be 5D");
    TORCH_CHECK(bias.numel() == conv.size(1),
                "bias size must match output channels");
    TORCH_CHECK(conv.device() == add.device() &&
                conv.device() == bias.device(),
                "inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.numel();
    const long long channels = conv.size(1);
    const long long spatial_size =
        conv.size(2) * conv.size(3) * conv.size(4);

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    if (n == 0) {
        return out;
    }

    const long long nvec = n / 4;
    constexpr int threads = 256;
    const long long work_items = nvec + ((n % 4) != 0 ? 1 : 0);
    long long block_count = (work_items + threads - 1) / threads;
    if (block_count > 65535) {
        block_count = 65535;
    }
    if (block_count < 1) {
        block_count = 1;
    }

    fused_epilogue_kernel<<<
        (unsigned int)block_count, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        nvec,
        n,
        channels,
        spatial_size);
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
            None,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups,
            self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
