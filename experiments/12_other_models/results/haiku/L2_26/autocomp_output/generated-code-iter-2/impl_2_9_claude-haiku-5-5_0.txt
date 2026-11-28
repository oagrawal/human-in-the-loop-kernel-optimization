import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: out = y * hardswish(y), where y = conv + bias[c] + add.
# hardswish(y) = y * clamp(y + 3, 0, 6) / 6, so out = y * (y * clamp(y + 3, 0, 6) / 6).
# The per-channel bias of the transposed convolution is folded in here, so the
# separate PyTorch bias add (one full read + write of the output) is eliminated.
fused_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void fused_bias_add_hardswish_mul_kernel(const float* __restrict__ conv,
                                                    const float* __restrict__ bias,
                                                    const float* __restrict__ add,
                                                    float* __restrict__ out,
                                                    unsigned int n,
                                                    unsigned int spatial,
                                                    unsigned int C) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        unsigned int c = (i / spatial) % C;
        float y = conv[i] + __ldg(&bias[c]) + add[i];
        float t = fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        out[i] = y * (y * t * (1.0f / 6.0f));
    }
}

torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda() && add.is_cuda(),
                "fused_forward: all inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32,
                "fused_forward: all inputs must be float32");
    TORCH_CHECK(conv.dim() == 5, "fused_forward: conv must be 5D (N, C, D, H, W)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "fused_forward: shape mismatch between conv and add");
    TORCH_CHECK(bias.numel() == conv.size(1), "fused_forward: bias must have out_channels elements");

    auto c = conv.contiguous();
    auto a = add.contiguous();
    auto b = bias.contiguous().view(-1);
    auto out = torch::empty_like(c);

    int64_t n = c.numel();
    if (n == 0) {
        return out;
    }
    TORCH_CHECK(n < (int64_t)(1LL << 31), "fused_forward: tensor too large for 32-bit indexing");

    unsigned int spatial = (unsigned int)(c.size(2) * c.size(3) * c.size(4));
    unsigned int C = (unsigned int)c.size(1);

    const int threads = 256;
    int64_t blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;

    c10::cuda::CUDAGuard guard(c.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_bias_add_hardswish_mul_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        c.data_ptr<float>(), b.data_ptr<float>(), a.data_ptr<float>(), out.data_ptr<float>(),
        (unsigned int)n, spatial, C);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor bias, torch::Tensor add);"
)

fused_ops = load_inline(
    name="fused_bias_add_hardswish_mul_v2",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_cuda_src,
    functions=["fused_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Performs a 3D transposed convolution (cuDNN) without its bias, then a single
    custom CUDA kernel computes: y = conv + bias[c] + add; out = y * hardswish(y).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused, kept for interface parity

    def forward(self, x, add_input):
        x = F.conv_transpose3d(
            x, self.conv_transpose.weight, None,
            stride=self.stride, padding=self.padding, output_padding=self.output_padding
        )
        return fused_ops.fused_forward(x, self.conv_transpose.bias.contiguous(), add_input)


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
        torch.rand(batch_size, in_channels, D, H, W, device="cuda"),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride, device="cuda"),
    ]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
