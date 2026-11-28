import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Epilogue for NCDHW (contiguous) conv output.
# t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
# Each thread handles one float4 (4 consecutive spatial positions of one (n, c) plane).
# Since S = D*H*W is divisible by 4, a float4 never crosses a channel boundary,
# so c = (float4_index / (S/4)) % C.
epi_nchw_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float hs_mul(float t) {
    const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

__global__ void epi_nchw_v4_kernel(const float4* __restrict__ conv,
                                   const float* __restrict__ bias,
                                   const float4* __restrict__ add,
                                   float4* __restrict__ out,
                                   int64_t total4, int64_t S4, int64_t C) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;

    const int64_t c = (i / S4) % C;
    const float b = __ldg(bias + c);

    const float4 cv = __ldg(conv + i);
    const float4 a  = __ldg(add + i);

    float4 o;
    o.x = hs_mul(cv.x + b + a.x);
    o.y = hs_mul(cv.y + b + a.y);
    o.z = hs_mul(cv.z + b + a.z);
    o.w = hs_mul(cv.w + b + a.w);
    out[i] = o;
}

torch::Tensor fused_nchw_epi_v4_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "conv and add must be 5D (NCDHW)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous (NCDHW)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t D = conv.size(2);
    const int64_t H = conv.size(3);
    const int64_t W = conv.size(4);
    const int64_t S = D * H * W;

    TORCH_CHECK(bias.numel() == C, "bias must have C_out elements");
    TORCH_CHECK(S % 4 == 0, "S = D*H*W must be divisible by 4 for float4 access");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16) == 0, "conv must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(add.data_ptr()) % 16) == 0, "add must be 16-byte aligned");

    auto out = torch::empty(conv.sizes(), conv.options());
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out must be 16-byte aligned");

    const int64_t numel = N * C * S;
    const int64_t total4 = numel / 4;
    const int64_t S4 = S / 4;

    const int threads = 256;
    const int64_t blocks64 = (total4 + threads - 1) / threads;
    const unsigned int blocks = (unsigned int)blocks64;

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_nchw_v4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<const float4*>(add.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        total4, S4, C);

    return out;
}
"""

epi_nchw_cpp_src = (
    "torch::Tensor fused_nchw_epi_v4_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_nchw_epi_v4_ext",
    cpp_sources=epi_nchw_cpp_src,
    cuda_sources=epi_nchw_cuda_src,
    functions=["fused_nchw_epi_v4_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d on a contiguous NCDHW input (cuDNN autotuned via benchmark mode),
    followed by a vectorized (float4) fused elementwise epilogue:
    t = conv + bias + add -> t * hardswish(t), all tensors NCDHW contiguous.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        torch.backends.cudnn.benchmark = True
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        conv = F.conv_transpose3d(x.contiguous(), self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        conv = conv.contiguous()
        return fused_ext.fused_nchw_epi_v4_cuda(conv,
                                                add_input.contiguous(),
                                                self.conv_transpose.bias.contiguous())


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
