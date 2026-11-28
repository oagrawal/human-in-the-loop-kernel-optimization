import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

// y = conv + bias[ch] + add; out = y * hardswish(y), hardswish(y) = y * relu6(y + 3) / 6 (FP32)
__device__ __forceinline__ float fused_bias_add_hardswish_mul_op(float c, float b, float a) {
    float y = (c + b) + a;
    float t = fminf(fmaxf(y + 3.f, 0.f), 6.f);
    return y * (y * t / 6.f);
}

__global__ void fused_bias_add_hardswish_mul_kernel(
        const float* __restrict__ conv,
        const float* __restrict__ add,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int64_t n,
        uint32_t spatial,
        uint32_t C,
        bool vec) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    if (vec) {
        // spatial % 4 == 0 guarantees all 4 elements of a float4 share one channel.
        const int64_t n4 = n / 4;
        const float4* c4 = reinterpret_cast<const float4*>(conv);
        const float4* a4 = reinterpret_cast<const float4*>(add);
        float4* o4 = reinterpret_cast<float4*>(out);

        for (int64_t i = tid; i < n4; i += stride) {
            const uint32_t base = (uint32_t)(i * 4);
            const uint32_t ch = (base / spatial) % C;
            const float b = bias[ch];
            float4 c = c4[i];
            float4 a = a4[i];
            float4 o;
            o.x = fused_bias_add_hardswish_mul_op(c.x, b, a.x);
            o.y = fused_bias_add_hardswish_mul_op(c.y, b, a.y);
            o.z = fused_bias_add_hardswish_mul_op(c.z, b, a.z);
            o.w = fused_bias_add_hardswish_mul_op(c.w, b, a.w);
            o4[i] = o;
        }
        // Tail elements (n % 4)
        for (int64_t i = n4 * 4 + tid; i < n; i += stride) {
            const uint32_t ch = ((uint32_t)i / spatial) % C;
            out[i] = fused_bias_add_hardswish_mul_op(conv[i], bias[ch], add[i]);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            const uint32_t ch = ((uint32_t)i / spatial) % C;
            out[i] = fused_bias_add_hardswish_mul_op(conv[i], bias[ch], add[i]);
        }
    }
}

torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, torch::Tensor addend) {
    auto c = conv.contiguous();
    auto a = addend.contiguous();
    auto b = bias.contiguous();

    TORCH_CHECK(c.is_cuda() && a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(c.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32, "addend must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(c.dim() == 5, "conv must be 5D (N, C, D, H, W)");
    TORCH_CHECK(c.numel() == a.numel(), "conv and addend must have the same numel");

    const int64_t C = c.size(1);
    TORCH_CHECK(b.numel() == C, "bias numel must equal out_channels");

    auto out = torch::empty_like(c);
    const int64_t n = c.numel();
    if (n == 0) {
        return out;
    }

    const int64_t spatial = c.size(2) * c.size(3) * c.size(4);

    const uintptr_t cp = reinterpret_cast<uintptr_t>(c.data_ptr<float>());
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a.data_ptr<float>());
    const uintptr_t op = reinterpret_cast<uintptr_t>(out.data_ptr<float>());
    const bool vec = (((cp | ap | op) & 15u) == 0) && (spatial % 4 == 0);

    const int64_t work = vec ? (n / 4 + (n % 4 ? 1 : 0)) : n;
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
        n,
        (uint32_t)spatial,
        (uint32_t)C,
        vec);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, torch::Tensor addend);"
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
    ConvTranspose3d (cuDNN, no bias) followed by a fused custom CUDA kernel computing
    y = conv + conv_bias[c] + add_input; out = y * hardswish(y).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=False
        )
        # Bias kept as a learned parameter, initialized like PyTorch's ConvTranspose default.
        if isinstance(kernel_size, int):
            ksize_prod = kernel_size ** 3
        else:
            ksize_prod = 1
            for k in kernel_size:
                ksize_prod *= k
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        bound = 1.0 / (out_channels * ksize_prod) ** 0.5
        nn.init.uniform_(self.conv_bias, -bound, bound)

        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused, kept for compatibility
        self.fused = fused_ext

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        return self.fused.fused_bias_add_hardswish_mul(x, self.conv_bias, add_input)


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
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
