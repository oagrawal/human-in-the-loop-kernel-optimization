import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: implicit-GEMM 3x3 conv (valid padding, stride 1, Cin=16, Cout=64)
# on TF32 tensor cores (WMMA), followed by channel-wise min of (conv[c] + bias[c])
# and tanh(tanh(.)). The 64-channel accumulator tile stays on-chip, so the full
# [N,64,OH,OW] conv output is never materialized in global memory.
#
# CTA tile: 4 output rows x 32 output cols x 64 output channels, one image.
# 8 warps; warp w owns pixels 16w..16w+15 (one half-row) x 64 channels
# (4 accumulator fragments of 16x16). K = 144 is processed in 18 steps of 8.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN       16
#define COUT      64
#define KSZ       3
#define KDIM      144            // CIN*KSZ*KSZ
#define TILE_R    4
#define TILE_C    32
#define PIX       128            // TILE_R*TILE_C
#define LDA       148            // KDIM + 4 pad (ldm must be multiple of 4 for fp32/tf32)
#define LDB       148            // KDIM + 4 pad
#define LDC       68             // COUT + 4 pad
#define NTHREADS  256

__global__ void __launch_bounds__(NTHREADS, 1)
conv_min_bias_tanh2_wmma_kernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int H, int W, int OH, int OW)
{
    extern __shared__ __align__(128) float smem[];
    float* Ash = smem;                    // [PIX][LDA]  im2col tile (tf32-rounded)
    float* Bsh = smem + PIX * LDA;        // [COUT][LDB] weights     (tf32-rounded)

    const int tid = threadIdx.x;
    const int ct  = blockIdx.x;           // column tile
    const int rt  = blockIdx.y;           // row tile
    const int n   = blockIdx.z;           // image
    const int oh0 = rt * TILE_R;
    const int ow0 = ct * TILE_C;

    // ---- Stage weights: w is [COUT][KDIM] contiguous ----
    for (int idx = tid; idx < COUT * KDIM; idx += NTHREADS) {
        int co = idx / KDIM;
        int k  = idx - co * KDIM;
        Bsh[co * LDB + k] = wmma::__float_to_tf32(w[idx]);
    }

    // ---- Stage im2col input tile: Ash[m][k], m = r*32 + c, k = ci*9 + kh*3 + kw ----
    // Consecutive threads take consecutive m (consecutive ow) -> coalesced global reads.
    for (int idx = tid; idx < KDIM * PIX; idx += NTHREADS) {
        int k  = idx / PIX;
        int m  = idx - k * PIX;
        int ci = k / 9;
        int rem = k - ci * 9;
        int kh = rem / 3;
        int kw = rem - kh * 3;
        int r  = m / TILE_C;
        int c  = m - r * TILE_C;
        int oh = oh0 + r;
        int ow = ow0 + c;
        float v = 0.f;
        if (oh < OH && ow < OW) {
            v = x[(((size_t)n * CIN + ci) * H + (oh + kh)) * W + (ow + kw)];
        }
        Ash[m * LDA + k] = wmma::__float_to_tf32(v);
    }
    __syncthreads();

    // ---- Tensor-core GEMM: [128 x 144] * [144 x 64] ----
    const int warp = tid >> 5;
    const int m0   = warp * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.f);

    #pragma unroll 1
    for (int kk = 0; kk < KDIM / 8; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, Ash + m0 * LDA + kk * 8, LDA);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
            // B(k, n) = Bsh[n][k]  -> col_major with ldm = LDB
            wmma::load_matrix_sync(b_frag, Bsh + j * 16 * LDB + kk * 8, LDB);
            wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
        }
    }

    // All warps must finish reading Ash before it is reused as the epilogue buffer.
    __syncthreads();

    float* Cs = Ash;                      // [PIX][LDC], fits within Ash region
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(Cs + m0 * LDC + j * 16, acc[j], LDC, wmma::mem_row_major);
    }
    __syncthreads();

    // ---- Fused epilogue: min over channels of (conv + bias), then tanh(tanh()) ----
    // Two threads per pixel (even/odd channels), combined with a lane shuffle.
    const int p = tid >> 1;
    const int h = tid & 1;
    float mn = INFINITY;
    #pragma unroll 8
    for (int i = 0; i < COUT / 2; ++i) {
        int co = 2 * i + h;
        mn = fminf(mn, Cs[p * LDC + co] + __ldg(bias + co));
    }
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));

    if (h == 0) {
        int r  = p / TILE_C;
        int c  = p - r * TILE_C;
        int oh = oh0 + r;
        int ow = ow0 + c;
        if (oh < OH && ow < OW) {
            out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(mn));
        }
    }
}

torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.size(1) == CIN, "in_channels must be 16");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == KSZ && w.size(3) == KSZ, "weight must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int64_t N = x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - (KSZ - 1);
    const int OW = W - (KSZ - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int row_tiles = (OH + TILE_R - 1) / TILE_R;
    const int col_tiles = (OW + TILE_C - 1) / TILE_C;
    dim3 grid(col_tiles, row_tiles, (unsigned int)N);

    const size_t smem_bytes = (size_t)(PIX * LDA + COUT * LDB) * sizeof(float);
    cudaFuncSetAttribute(conv_min_bias_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_bias_tanh2_wmma_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_bias_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution followed by channel-wise min of (conv + bias) and double tanh,
    computed by a single fused TF32 tensor-core kernel. The conv output is never
    written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        w = self.conv.weight.contiguous()
        b = self.conv.bias.contiguous()
        return self.fused.conv_min_bias_tanh2_cuda(x, w, b)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
