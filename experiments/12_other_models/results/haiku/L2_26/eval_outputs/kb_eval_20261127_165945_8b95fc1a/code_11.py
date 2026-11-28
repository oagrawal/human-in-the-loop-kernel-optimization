import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: y = conv + bias[c] + add, out = y * hardswish(y).
# hardswish(y) = y * clamp(y + 3, 0, 6) / 6.
# The conv output is contiguous NCDHW, so for flat index i:
#   c = (i / S) % C, where S = D*H*W and C = channels.
# Each thread handles 4 consecutive floats (float4). Since S % 4 == 0,
# all 4 share the same channel, so one bias load serves the whole vector.
fused_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

__device__ __forceinline__ float bias_add_hardswish_mul(float y) {
    float t = fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (y * t * (1.0f / 6.0f));
}

__global__ void fused_bias_add_hardswish_mul_kernel(
        const float* __restrict__ conv,
        const float* __restrict__ add,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int n, int S, int C) {
    const int n4 = n >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(conv);
    const float4* a4 = reinterpret_cast<const float4*>(add);
    float4* o4 = reinterpret_cast<float4*>(out);

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < n4; i += stride) {
        const int ch = ((i << 2) / S) % C;
        const float b = __ldg(bias + ch);
        const float4 cv = c4[i];
        const float4 av = a4[i];
        float4 r;
        float y0 = (cv.x + b) + av.x;
        float y1 = (cv.y + b) + av.y;
        float y2 = (cv.z + b) + av.z;
        float y3 = (cv.w + b) + av.w;
        r.x = bias_add_hardswish_mul(y0);
        r.y = bias_add_hardswish_mul(y1);
        r.z = bias_add_hardswish_mul(y2);
        r.w = bias_add_hardswish_mul(y3);
        o4[i] = r;
    }

    // Scalar tail (only if n % 4 != 0; not hit when S % 4 == 0 but kept for safety)
    for (int j = (n4 << 2) + tid; j < n; j += stride) {
        const int ch = (j / S) % C;
        float y = (conv[j] + __ldg(bias + ch)) + add[j];
        out[j] = bias_add_hardswish_mul(y);
    }
}

torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "fused_forward: all inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "fused_forward: all inputs must be float32");
    TORCH_CHECK(conv.sizes() == add.sizes(), "fused_forward: conv/add shape mismatch");
    TORCH_CHECK(conv.dim() >= 2, "fused_forward: conv must have a channel dim");

    auto c = conv.contiguous();
    auto a = add.contiguous();
    auto b = bias.contiguous();

    const int64_t C64 = c.size(1);
    TORCH_CHECK(b.numel() == C64, "fused_forward: bias numel must equal channels");

    auto out = torch::empty_like(c);
    const int64_t n64 = c.numel();
    if (n64 == 0) {
        return out;
    }
    TORCH_CHECK(n64 <= INT32_MAX, "fused_forward: tensor too large for 32-bit indexing");

    const int64_t S64 = n64 / (c.size(0) * C64);
    TORCH_CHECK(S64 % 4 == 0, "fused_forward: spatial size per channel must be divisible by 4");

    const int n = (int)n64;
    const int S = (int)S64;
    const int C = (int)C64;

    const int threads = 256;
    int64_t n4 = n64 / 4;
    int64_t blocks = (n4 + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;

    c10::cuda::CUDAGuard guard(c.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_bias_add_hardswish_mul_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        c.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
        out.data_ptr<float>(), n, S, C);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_src = "torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_add_bias_hardswish_mul",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_cuda_src,
    functions=["fused_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3D transposed convolution (cuDNN, bias handled separately), then a single
    custom CUDA kernel that applies the per-channel conv bias, the add, HardSwish,
    and the multiply.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = F.conv_transpose3d(
            x, self.conv_transpose.weight, None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
        )
        return fused_ops.fused_forward(x, add_input, self.conv_transpose.bias)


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
    return [
        torch.rand(batch_size, in_channels, D, H, W),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride),
    ]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
