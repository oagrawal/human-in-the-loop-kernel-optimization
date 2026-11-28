import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue over an NDHWC (channels_last_3d) conv output:
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# The conv output and the result share NDHWC layout, so the conv's NHWC kernel
# needs no layout round-trip. `add` stays in NCDHW and is gathered with stride S.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Thread index i enumerates float4 groups of the NDHWC conv/out buffers:
//   i = p * CG + cg,  p = n*S + s (pixel index),  cg = channel group (4 channels)
__global__ void epi_cl3d_kernel(const float4* __restrict__ conv4,
                                const float* __restrict__ add,
                                const float4* __restrict__ bias4,
                                float4* __restrict__ out4,
                                unsigned int n4,
                                unsigned int CG,
                                unsigned int S,
                                unsigned int C) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = idx; i < n4; i += stride) {
        unsigned int p = i / CG;
        unsigned int cg = i - p * CG;
        unsigned int n = p / S;
        unsigned int s = p - n * S;

        float4 cv = conv4[i];
        float4 bv = bias4[cg];

        // add is NCDHW: element (n, c, s) at (n*C + c)*S + s, with c = cg*4 + k
        const float* ab = add + ((size_t)n * C + (size_t)cg * 4) * S + s;

        float4 ov;
        ov.x = epi_bias(cv.x, bv.x, ab[0]);
        ov.y = epi_bias(cv.y, bv.y, ab[(size_t)S]);
        ov.z = epi_bias(cv.z, bv.z, ab[(size_t)2 * S]);
        ov.w = epi_bias(cv.w, bv.w, ab[(size_t)3 * S]);
        out4[i] = ov;
    }
}

torch::Tensor fused_epi_cl3d(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "expected 5D NCDHW-shaped tensors");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3D),
                "conv must be channels_last_3d (NDHWC) contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(C % 4 == 0, "channel count must be a multiple of 4");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");

    auto out = at::empty_like(conv, at::MemoryFormat::ChannelsLast3D);

    int64_t CG = C / 4;
    int64_t n4 = N * S * CG;
    TORCH_CHECK(n4 < (int64_t)1 << 31, "tensor too large for 32-bit indexing");
    if (n4 == 0) return out;

    const int threads = 256;
    int64_t blocks = (n4 + threads - 1) / threads;
    if (blocks > ((int64_t)1 << 16)) blocks = (int64_t)1 << 16;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    epi_cl3d_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        add.data_ptr<float>(),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        (unsigned int)n4, (unsigned int)CG, (unsigned int)S, (unsigned int)C);

    return out;
}
"""

cpp_src = "torch::Tensor fused_epi_cl3d(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_epi_cl3d_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epi_cl3d"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d run in channels_last_3d (NDHWC) so cuDNN's NHWC kernel
    produces NDHWC output directly, followed by a fused
    (conv + bias + add) -> x * hardswish(x) epilogue that writes NDHWC output.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        # Store the weight in channels_last_3d once, so cuDNN uses the NHWC path.
        self.conv_transpose.weight.data = self.conv_transpose.weight.data.contiguous(
            memory_format=torch.channels_last_3d)

        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias (fan_in from weight.size(1) * k^3).
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv = self.conv_transpose(x)
        # No-op when cuDNN already returns NDHWC; guarantees the layout the kernel expects.
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return fused_ext.fused_epi_cl3d(conv, add_input.contiguous(), self.conv_bias.contiguous())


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
