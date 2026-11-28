import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue: bias add + residual add + x * hardswish(x), with the
# NDHWC -> NCDHW layout transpose done on-chip through shared memory.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

constexpr int S_TILE = 32;   // spatial positions per block
constexpr int CH = 64;       // output channels (must match)
constexpr int PAD = 65;      // padding to avoid shared-memory bank conflicts

// t = (conv + bias) + add; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float c, float a, float b) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv_ndhwc : physically NDHWC (channels-last), shape (N, D, H, W, C)
// add_ncdhw  : contiguous NCDHW
// out_ncdhw  : contiguous NCDHW
// Each block: one batch element n, S_TILE consecutive spatial positions, all CH channels.
__global__ void epi_transpose_tile_kernel(const float* __restrict__ conv_ndhwc,
                                          const float* __restrict__ add_ncdhw,
                                          float* __restrict__ out_ncdhw,
                                          const float* __restrict__ bias,
                                          int64_t dhw,
                                          int64_t tiles_per_n) {
    __shared__ float tile[S_TILE * PAD];

    int64_t blk = (int64_t)blockIdx.x;
    int n = (int)(blk / tiles_per_n);
    int64_t s0 = (blk % tiles_per_n) * S_TILE;

    // NDHWC: the (S_TILE x CH) block is contiguous -> coalesced loads
    const float* src = conv_ndhwc + ((int64_t)n * dhw + s0) * CH;
    for (int i = threadIdx.x; i < S_TILE * CH; i += blockDim.x) {
        int s = i / CH;
        int c = i % CH;
        tile[s * PAD + c] = src[i];
    }
    __syncthreads();

    // NCDHW: consecutive threads map to consecutive s for fixed c -> coalesced
    for (int j = threadIdx.x; j < CH * S_TILE; j += blockDim.x) {
        int c = j / S_TILE;
        int s = j % S_TILE;
        int64_t g = ((int64_t)n * CH + c) * dhw + s0 + s;
        float cv = tile[s * PAD + c];
        out_ncdhw[g] = epi(cv, add_ncdhw[g], bias[c]);
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d (NDHWC) contiguous");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(), "add and bias must be contiguous");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (N, C, D, H, W)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t dhw = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(C == CH, "out_channels must be 64 for this kernel");
    TORCH_CHECK(bias.numel() == C, "bias must have numel == out_channels");
    TORCH_CHECK(dhw % S_TILE == 0, "D*H*W must be divisible by 32");

    // Contiguous NCDHW output (not channels-last)
    auto out = torch::empty(conv.sizes(), conv.options());

    int64_t tiles_per_n = dhw / S_TILE;
    int64_t blocks = N * tiles_per_n;
    if (blocks > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        epi_transpose_tile_kernel<<<(unsigned)blocks, 256, 0, stream>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            out.data_ptr<float>(),
            bias.data_ptr<float>(),
            dhw,
            tiles_per_n);
    }
    return out;
}
"""

cpp_src = ("torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, "
           "torch::Tensor add);")

fused_ext = load_inline(
    name="fused_add_hardswish_mul_tile_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_add_hardswish_mul"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed channels-last (NDHWC) so cuDNN uses its native
    kernel layout, followed by a fused epilogue that adds bias, adds the
    residual input, applies x * hardswish(x), and writes NCDHW output via an
    on-chip shared-memory transpose.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x, self.conv_transpose.weight, None,
                                  stride=self.conv_transpose.stride,
                                  padding=self.conv_transpose.padding,
                                  output_padding=self.conv_transpose.output_padding)
        # No-op when cuDNN already returns NDHWC; guarantees the kernel's layout contract.
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return fused_ext.fused_add_hardswish_mul(conv,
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
