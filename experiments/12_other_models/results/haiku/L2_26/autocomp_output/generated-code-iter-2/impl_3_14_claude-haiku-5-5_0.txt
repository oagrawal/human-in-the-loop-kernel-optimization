import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue: y = conv + bias[c] + addend; out = y * hardswish(y)
# hardswish(y) = y * relu6(y + 3) / 6, computed in FP32.
fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

// Computes y = c + a (c already includes the per-channel bias) and returns
// y * hardswish(y) = y * (y * relu6(y + 3) / 6).
__device__ __forceinline__ float bias_hs_mul_op(float c, float a) {
    float y = c + a;
    float t = fminf(fmaxf(y + 3.f, 0.f), 6.f);
    return y * (y * t / 6.f);
}

__global__ void fused_bias_add_hardswish_mul_kernel(
        const float* __restrict__ conv,
        const float* __restrict__ add,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int n,
        int spatial,
        int C,
        bool vec) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (vec) {
        // spatial % 4 == 0 guarantees the four lanes of a float4 share a channel.
        const int n4 = n >> 2;
        const float4* c4 = reinterpret_cast<const float4*>(conv);
        const float4* a4 = reinterpret_cast<const float4*>(add);
        float4* o4 = reinterpret_cast<float4*>(out);

        for (int i = tid; i < n4; i += stride) {
            const int ch = ((i << 2) / spatial) % C;
            const float b = __ldg(bias + ch);
            float4 c = c4[i];
            float4 a = a4[i];
            float4 o;
            o.x = bias_hs_mul_op(c.x + b, a.x);
            o.y = bias_hs_mul_op(c.y + b, a.y);
            o.z = bias_hs_mul_op(c.z + b, a.z);
            o.w = bias_hs_mul_op(c.w + b, a.w);
            o4[i] = o;
        }
        // Tail (n % 4 == 0 in practice, kept for generality)
        for (int i = (n4 << 2) + tid; i < n; i += stride) {
            const int ch = (i / spatial) % C;
            out[i] = bias_hs_mul_op(conv[i] + __ldg(bias + ch), add[i]);
        }
    } else {
        for (int i = tid; i < n; i += stride) {
            const int ch = (i / spatial) % C;
            out[i] = bias_hs_mul_op(conv[i] + __ldg(bias + ch), add[i]);
        }
    }
}

torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor addend, torch::Tensor bias) {
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D NCDHW tensor");
    auto c = conv.contiguous();
    auto a = addend.contiguous();
    auto b = bias.contiguous();

    TORCH_CHECK(c.is_cuda() && a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(c.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32, "addend must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(c.numel() == a.numel(), "conv and addend must have the same numel");

    const int64_t C64 = c.size(1);
    const int64_t spatial64 = c.size(2) * c.size(3) * c.size(4);
    TORCH_CHECK(b.numel() == C64, "bias must have numel == number of channels");
    TORCH_CHECK(c.numel() < (int64_t(1) << 31), "tensor too large for 32-bit indexing");

    auto out = torch::empty_like(c);
    const int64_t n64 = c.numel();
    if (n64 == 0) {
        return out;
    }

    const uintptr_t cp = reinterpret_cast<uintptr_t>(c.data_ptr<float>());
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a.data_ptr<float>());
    const uintptr_t op = reinterpret_cast<uintptr_t>(out.data_ptr<float>());
    const bool aligned = ((cp | ap | op) & 15u) == 0;
    const bool vec = aligned && (spatial64 % 4 == 0);

    const int64_t work = vec ? (n64 / 4 + (n64 % 4 ? 1 : 0)) : n64;
    const int block_size = 256;
    int64_t num_blocks = (work + block_size - 1) / block_size;
    if (num_blocks < 1) num_blocks = 1;
    if (num_blocks > 8192) num_blocks = 8192;

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_bias_add_hardswish_mul_kernel<<<(unsigned int)num_blocks, block_size, 0, stream>>>(
        c.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)n64,
        (int)spatial64,
        (int)C64,
        vec);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor addend, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_ext",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_bias_add_hardswish_mul"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (cuDNN, without its internal bias add) followed by a fused
    custom CUDA kernel computing:
        y = conv + bias[c] + add_input
        out = y * hardswish(y)
    The bias add is folded into the fused kernel, removing one full DRAM pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused = fused_ext

    def forward(self, x, add_input):
        ct = self.conv_transpose
        # Run the transposed convolution without its bias; the bias is applied in the fused kernel.
        x = F.conv_transpose3d(
            x, ct.weight, None,
            ct.stride, ct.padding, ct.output_padding,
            ct.groups, ct.dilation
        )
        return self.fused.fused_bias_add_hardswish_mul(x, add_input, ct.bias)


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)


def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
