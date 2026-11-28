import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Epilogue over NDHWC conv output, with `add` read in NCDHW through a shared-memory transpose.
#   t   = conv[n, c, s] + bias[c] + add[n, c, s]
#   out = t * hardswish(t) = t * t * clamp(t + 3, 0, 6) / 6
# Layouts:
#   conv : channels_last_3d, logically [N][S][C]  (C innermost)
#   add  : NCDHW contiguous,  logically [N][C][S]  (S innermost)
#   out  : channels_last_3d, logically [N][S][C]
# Block tile: 64 channels x 32 consecutive voxels (S = D*H*W), one (tile, n) per block.

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int TILE_S = 32;
constexpr int TILE_C = 64;
constexpr int THREADS = 256;

// t * hardswish(t) where t is the pre-activation value.
__device__ __forceinline__ float hs_mul(float t) {
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

__global__ void __launch_bounds__(THREADS)
fused_epi_cl_kernel(const float* __restrict__ conv,   // NDHWC: [N][S][C]
                    const float* __restrict__ bias,   // [C]
                    const float* __restrict__ add,    // NCDHW: [N][C][S]
                    float* __restrict__ out,          // NDHWC: [N][S][C]
                    int S, int C) {
    __shared__ float tile[TILE_C][TILE_S + 1];  // +1 padding avoids bank conflicts

    const int n  = blockIdx.y;
    const int s0 = blockIdx.x * TILE_S;
    const int tid = threadIdx.x;

    // ---- Load phase: coalesced reads of add[n, c, s0:s0+32] into shared memory ----
    {
        const int j  = tid & (TILE_S - 1);   // spatial offset within tile
        const int cg = tid >> 5;             // 0..7
        const int s  = s0 + j;
        if (s < S) {
            const float* add_n = add + (size_t)n * C * S;
            #pragma unroll
            for (int k = 0; k < TILE_C / 8; ++k) {
                const int c = cg + 8 * k;
                tile[c][j] = add_n[(size_t)c * S + s];
            }
        }
    }
    __syncthreads();

    // ---- Compute phase: channel is the fastest-varying thread index ----
    {
        const int c  = tid & (TILE_C - 1);   // channel handled by this thread (fixed)
        const int sr = tid >> 6;             // 0..3
        const float b = __ldg(bias + c);

        #pragma unroll
        for (int p = 0; p < TILE_S / 4; ++p) {
            const int sl = sr + 4 * p;       // local spatial index
            const int sg = s0 + sl;          // global spatial index
            if (sg < S) {
                const size_t idx = ((size_t)n * S + sg) * C + c;
                const float t = conv[idx] + b + tile[c][sl];
                out[idx] = hs_mul(t);
            }
        }
    }
}

torch::Tensor fused_bias_add_hardswish_cl(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "conv and add must be 5D");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(torch::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d (NDHWC) contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be NCDHW contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(C == TILE_C, "this kernel is specialized for 64 output channels");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");

    // Output keeps channels_last_3d layout so no layout conversion is needed.
    auto out = torch::empty(conv.sizes(),
                            conv.options().memory_format(torch::MemoryFormat::ChannelsLast3d));
    if (conv.numel() == 0) {
        return out;
    }

    dim3 grid((unsigned)((S + TILE_S - 1) / TILE_S), (unsigned)N);
    dim3 block(THREADS);
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_epi_cl_kernel<<<grid, block, 0, stream.stream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)S, (int)C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_bias_add_hardswish_cl("
           "torch::Tensor conv, torch::Tensor add, torch::Tensor bias);")

fused_ext = load_inline(
    name="fused_epi_channels_last_3d_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed in channels_last_3d (NDHWC) so cuDNN writes NDHWC directly,
    followed by a fused epilogue: t = conv + bias + add -> t * hardswish(t).
    The output is returned in channels_last_3d layout (same values, different strides).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        w_cl = self.conv_transpose.weight.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x_cl, w_cl, None,
                                  self.conv_transpose.stride,
                                  self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        return fused_ext.fused_bias_add_hardswish_cl(conv,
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
