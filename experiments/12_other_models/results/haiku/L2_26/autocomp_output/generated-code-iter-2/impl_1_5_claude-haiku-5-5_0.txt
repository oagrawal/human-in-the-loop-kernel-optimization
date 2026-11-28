import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

// t = (conv + bias) + add; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float c, float a, float b) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Each float4 index i covers flat offsets 4i..4i+3. Since dhw % 4 == 0,
// all four lanes belong to the same (n, c) block, so one bias lookup suffices.
__global__ void epi_vec4_kernel(const float4* __restrict__ c,
                                const float4* __restrict__ a,
                                float4* __restrict__ o,
                                const float* __restrict__ bias,
                                int64_t dhw, int C, int64_t n4) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n4; i += stride) {
        int64_t ch = ((i * 4) / dhw) % (int64_t)C;
        float b = bias[ch];
        float4 cv = c[i];
        float4 av = a[i];
        float4 ov;
        ov.x = epi(cv.x, av.x, b);
        ov.y = epi(cv.y, av.y, b);
        ov.z = epi(cv.z, av.z, b);
        ov.w = epi(cv.w, av.w, b);
        o[i] = ov;
    }
}

__global__ void epi_tail_kernel(const float* __restrict__ c,
                                const float* __restrict__ a,
                                float* __restrict__ o,
                                const float* __restrict__ bias,
                                int64_t dhw, int C,
                                int64_t start, int64_t n) {
    int64_t i = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int64_t ch = (i / dhw) % (int64_t)C;
        o[i] = epi(c[i], a[i], bias[ch]);
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous() && add.is_contiguous(),
                "contiguous inputs required");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (N, C, D, H, W)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    const int64_t C = conv.size(1);
    const int64_t dhw = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have numel == out_channels");
    TORCH_CHECK(dhw % 4 == 0, "D*H*W must be divisible by 4 for vec4 channel mapping");

    auto out = torch::empty_like(conv);
    int64_t n = conv.numel();
    int64_t n4 = n / 4;
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (n4 > 0) {
        int64_t blocks = std::min<int64_t>((n4 + threads - 1) / threads, (int64_t)1 << 16);
        epi_vec4_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(conv.data_ptr<float>()),
            reinterpret_cast<const float4*>(add.data_ptr<float>()),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            bias.data_ptr<float>(),
            dhw, (int)C, n4);
    }

    int64_t start = n4 * 4;
    int64_t tail = n - start;
    if (tail > 0) {
        unsigned blocks = (unsigned)((tail + threads - 1) / threads);
        epi_tail_kernel<<<blocks, threads, 0, stream>>>(
            conv.data_ptr<float>(), add.data_ptr<float>(), out.data_ptr<float>(),
            bias.data_ptr<float>(), dhw, (int)C, start, n);
    }
    return out;
}
"""

cpp_src = ("torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, "
           "torch::Tensor add);")

fused_ext = load_inline(
    name="fused_add_hardswish_mul_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_add_hardswish_mul"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (bias folded into the fused epilogue) followed by
    (x + add) -> x * hardswish(x).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x = F.conv_transpose3d(x, self.conv_transpose.weight, None,
                               stride=self.conv_transpose.stride,
                               padding=self.conv_transpose.padding,
                               output_padding=self.conv_transpose.output_padding)
        return fused_ext.fused_add_hardswish_mul(x.contiguous(),
                                                 self.conv_transpose.bias.contiguous(),
                                                 add_input.contiguous())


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
