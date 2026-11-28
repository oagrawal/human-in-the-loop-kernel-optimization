import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

// t = conv + bias[c] + add; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float c, float a) {
    float t = c + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Vector path: each float4 lies entirely within one (n, c) plane because DHW % 4 == 0.
// dhw4 = DHW / 4 (number of float4 per channel plane), C_out = number of channels.
__global__ void epi_bias_vec4_kernel(const float4* __restrict__ c,
                                     const float* __restrict__ bias,
                                     const float4* __restrict__ a,
                                     float4* __restrict__ o,
                                     int64_t n4,
                                     unsigned dhw4,
                                     unsigned C_out) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n4; i += stride) {
        unsigned ch = ((unsigned)i / dhw4) % C_out;
        float b = __ldg(bias + ch);
        float4 cv = c[i];
        float4 av = a[i];
        float4 ov;
        ov.x = epi(cv.x + b, av.x);
        ov.y = epi(cv.y + b, av.y);
        ov.z = epi(cv.z + b, av.z);
        ov.w = epi(cv.w + b, av.w);
        o[i] = ov;
    }
}

// Scalar tail path for any leftover elements.
__global__ void epi_bias_tail_kernel(const float* __restrict__ c,
                                     const float* __restrict__ bias,
                                     const float* __restrict__ a,
                                     float* __restrict__ o,
                                     int64_t start, int64_t n,
                                     unsigned dhw,
                                     unsigned C_out) {
    int64_t i = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned ch = ((unsigned)i / dhw) % C_out;
        o[i] = epi(c[i] + __ldg(bias + ch), a[i]);
    }
}

torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous() && bias.is_contiguous(),
                "contiguous inputs required");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (NCDHW)");

    const int64_t C_out = conv.size(1);
    const int64_t DHW = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C_out, "bias must have C_out elements");
    TORCH_CHECK(DHW % 4 == 0, "D*H*W must be divisible by 4");

    auto out = torch::empty_like(conv);
    int64_t n = conv.numel();
    int64_t n4 = n / 4;
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const float* conv_p = conv.data_ptr<float>();
    const float* add_p = add.data_ptr<float>();
    const float* bias_p = bias.data_ptr<float>();
    float* out_p = out.data_ptr<float>();

    if (n4 > 0) {
        int64_t blocks = std::min<int64_t>((n4 + threads - 1) / threads, (int64_t)1 << 16);
        epi_bias_vec4_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(conv_p),
            bias_p,
            reinterpret_cast<const float4*>(add_p),
            reinterpret_cast<float4*>(out_p),
            n4,
            (unsigned)(DHW / 4),
            (unsigned)C_out);
    }

    int64_t start = n4 * 4;
    int64_t tail = n - start;
    if (tail > 0) {
        unsigned blocks = (unsigned)((tail + threads - 1) / threads);
        epi_bias_tail_kernel<<<blocks, threads, 0, stream>>>(
            conv_p, bias_p, add_p, out_p, start, n, (unsigned)DHW, (unsigned)C_out);
    }
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_mul"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (bias applied inside the fused epilogue) followed by
    t = conv + bias + add -> t * hardswish(t).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        conv = F.conv_transpose3d(x, self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        return fused_ext.fused_bias_add_hardswish_mul(conv.contiguous(),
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
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
