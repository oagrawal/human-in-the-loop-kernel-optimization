import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue: t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# The conv bias add (previously a separate aten::add_ pass) is folded into this kernel.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Each float4 lies entirely inside one (n, c) slab because S = D*H*W is a multiple of 4.
__global__ void epi_bias_vec4_kernel(const float4* __restrict__ c,
                                     const float4* __restrict__ a,
                                     const float* __restrict__ bias,
                                     float4* __restrict__ o,
                                     int64_t n4, int64_t S, int64_t C) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n4; i += stride) {
        int64_t ch = ((i * 4) / S) % C;
        float b = bias[ch];
        float4 cv = c[i];
        float4 av = a[i];
        float4 ov;
        ov.x = epi_bias(cv.x, b, av.x);
        ov.y = epi_bias(cv.y, b, av.y);
        ov.z = epi_bias(cv.z, b, av.z);
        ov.w = epi_bias(cv.w, b, av.w);
        o[i] = ov;
    }
}

__global__ void epi_bias_tail_kernel(const float* __restrict__ c,
                                     const float* __restrict__ a,
                                     const float* __restrict__ bias,
                                     float* __restrict__ o,
                                     int64_t start, int64_t n, int64_t S, int64_t C) {
    int64_t i = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int64_t ch = (i / S) % C;
        o[i] = epi_bias(c[i], bias[ch], a[i]);
    }
}

torch::Tensor fused_bias_add_hardswish_mul(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous() && bias.is_contiguous(),
                "contiguous inputs required");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.dim() >= 3, "expected NC... tensor");

    int64_t C = conv.size(1);
    int64_t S = 1;
    for (int d = 2; d < conv.dim(); ++d) S *= conv.size(d);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % 4 == 0, "spatial size S = D*H*W must be a multiple of 4");

    auto out = torch::empty_like(conv);
    int64_t n = conv.numel();
    int64_t n4 = n / 4;
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (n4 > 0) {
        int64_t blocks = std::min<int64_t>((n4 + threads - 1) / threads, (int64_t)1 << 16);
        epi_bias_vec4_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(conv.data_ptr<float>()),
            reinterpret_cast<const float4*>(add.data_ptr<float>()),
            bias.data_ptr<float>(),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            n4, S, C);
    }

    int64_t start = n4 * 4;
    int64_t tail = n - start;
    if (tail > 0) {
        unsigned blocks = (unsigned)((tail + threads - 1) / threads);
        epi_bias_tail_kernel<<<blocks, threads, 0, stream>>>(
            conv.data_ptr<float>(), add.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), start, n, S, C);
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
    ConvTranspose3d (bias handled in the fused kernel) followed by a fused
    (conv + bias + add) -> x * hardswish(x) epilogue.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias (fan_in from weight.size(1) * k^3).
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        x = self.conv_transpose(x).contiguous()
        return fused_ext.fused_bias_add_hardswish_mul(x, add_input.contiguous(), self.conv_bias.contiguous())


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
