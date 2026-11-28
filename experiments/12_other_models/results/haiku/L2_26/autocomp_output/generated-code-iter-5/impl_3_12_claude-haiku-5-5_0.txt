import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue with folded layout conversion (float4-vectorized, two spatial tiles per thread):
#   conv : NDHWC (channels_last_3d) physical layout, read as float4 over channels
#   add  : NCDHW, read as float4 over spatial
#   out  : NCDHW, written as float4 over spatial
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# Tile: 64 spatial rows x 32 channels in shared memory (padded to 33 columns).
# Block = 256 threads (1-D). Each thread moves two float4 chunks per phase.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#define TILE 32      // channels per tile
#define SROWS 64     // spatial positions per tile

__device__ __forceinline__ float epi_act(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// grid = (S/64, C/32, N), block = 256 threads (1-D)
__global__ void __launch_bounds__(256)
epi_transpose_v5_kernel(const float* __restrict__ conv,   // NDHWC: [n][s][c]
                        const float* __restrict__ add,    // NCDHW: [n][c][s]
                        const float* __restrict__ bias,   // [C]
                        float* __restrict__ out,          // NCDHW: [n][c][s]
                        int64_t S, int64_t C) {
    __shared__ float tile[SROWS][TILE + 1];

    const int tid = threadIdx.x;      // 0..255
    const int tx4 = tid & 7;          // float4 index along channels (load phase)
    const int sr  = tid >> 3;         // spatial row 0..31 (load phase, +32 for second chunk)
    const int sx  = tid & 7;          // float4 index along spatial (store phase)
    const int cl  = tid >> 3;         // channel row 0..31 (store phase)

    const int64_t n  = blockIdx.z;
    const int64_t c0 = (int64_t)blockIdx.y * TILE;
    const int64_t s0 = (int64_t)blockIdx.x * SROWS;
    const int64_t c  = c0 + cl;

    const float* cbase = conv + n * S * C;
    const float* abase = add + n * C * S;
    float* obase = out + n * C * S;

    // Load phase: two 16-byte coalesced reads of the NDHWC conv tile.
    float4 v0 = reinterpret_cast<const float4*>(cbase + (s0 + sr)      * C + c0)[tx4];
    float4 v1 = reinterpret_cast<const float4*>(cbase + (s0 + sr + 32) * C + c0)[tx4];

    // Prefetch add operands and bias before the barrier (independent of conv tile).
    float4 a0 = reinterpret_cast<const float4*>(abase + c * S + s0)[sx];
    float4 a1 = reinterpret_cast<const float4*>(abase + c * S + s0)[sx + 8];
    float  b  = bias[c];

    tile[sr][4 * tx4 + 0] = v0.x;
    tile[sr][4 * tx4 + 1] = v0.y;
    tile[sr][4 * tx4 + 2] = v0.z;
    tile[sr][4 * tx4 + 3] = v0.w;

    tile[sr + 32][4 * tx4 + 0] = v1.x;
    tile[sr + 32][4 * tx4 + 1] = v1.y;
    tile[sr + 32][4 * tx4 + 2] = v1.z;
    tile[sr + 32][4 * tx4 + 3] = v1.w;
    __syncthreads();

    // Store phase: transposed reads from shared memory (conflict-free with padding).
    float4 cv0, cv1;
    cv0.x = tile[4 * sx + 0][cl];
    cv0.y = tile[4 * sx + 1][cl];
    cv0.z = tile[4 * sx + 2][cl];
    cv0.w = tile[4 * sx + 3][cl];

    cv1.x = tile[32 + 4 * sx + 0][cl];
    cv1.y = tile[32 + 4 * sx + 1][cl];
    cv1.z = tile[32 + 4 * sx + 2][cl];
    cv1.w = tile[32 + 4 * sx + 3][cl];

    float4 o0, o1;
    o0.x = epi_act(cv0.x, b, a0.x);
    o0.y = epi_act(cv0.y, b, a0.y);
    o0.z = epi_act(cv0.z, b, a0.z);
    o0.w = epi_act(cv0.w, b, a0.w);

    o1.x = epi_act(cv1.x, b, a1.x);
    o1.y = epi_act(cv1.y, b, a1.y);
    o1.z = epi_act(cv1.z, b, a1.z);
    o1.w = epi_act(cv1.w, b, a1.w);

    float4* dst = reinterpret_cast<float4*>(obase + c * S + s0);
    dst[sx]     = o0;
    dst[sx + 8] = o1;
}

torch::Tensor fused_epilogue_cl(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5, "expected 5D NCDHW-shaped tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv output must be channels_last_3d contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % SROWS == 0, "S = D*H*W must be a multiple of 64");
    TORCH_CHECK(C % TILE == 0, "C must be a multiple of 32");

    auto out = torch::empty(add.sizes(), add.options());   // contiguous NCDHW

    dim3 grid((unsigned)(S / SROWS), (unsigned)(C / TILE), (unsigned)N);
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_transpose_v5_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(), add.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), S, C);

    return out;
}
"""

cpp_src = "torch::Tensor fused_epilogue_cl(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_epilogue_cl_v5_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epilogue_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (no bias) with channels-last output, followed by a fused
    (conv + bias + add) -> x * hardswish(x) epilogue that also performs the
    NDHWC -> NCDHW layout conversion in shared memory using float4 accesses.
    Each thread handles two spatial float4 chunks per phase.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        # NHWC input so cuDNN produces an NHWC (channels_last_3d) output directly.
        x = x.contiguous(memory_format=torch.channels_last_3d)
        y = self.conv_transpose(x)
        # No-op when cuDNN already returned channels_last_3d; keeps the kernel's layout contract.
        y = y.contiguous(memory_format=torch.channels_last_3d)
        return fused_ext.fused_epilogue_cl(y, add_input.contiguous(), self.conv_bias.contiguous())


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
