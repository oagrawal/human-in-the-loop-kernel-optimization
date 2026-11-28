import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused implicit-GEMM convolution (TF32 tensor cores via WMMA) + channel-min
# + bias add + double tanh.  The conv output y is never materialized.
#
#   out[n,0,oh,ow] = tanh(tanh(min_c(conv[n,c,oh,ow] + bias[c])))
#
# Tile: 64 consecutive output pixels in one output row x all 64 output channels.
# GEMM view per tile: M = 64 pixels, N = 64 oc, K = 16 ch x 9 taps (tap-major).
# Input slabs (3 kw-shifted copies, 256B-aligned rows) feed WMMA matrix_a fragments,
# weights (tf32-rounded, Wt[tap][c][oc]) live in smem for the whole persistent CTA.

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

#define C_IN        16
#define C_OUT       64
#define KSZ         3
#define TILE_W      64
#define NTHREADS    256
#define SLAB        (C_IN * KSZ * TILE_W)        // 3072 floats per kw slab
#define XS_FLOATS   (KSZ * SLAB)                 // 9216 floats = 36 KB
#define WT_FLOATS   (KSZ * KSZ * C_IN * C_OUT)   // 9216 floats = 36 KB
#define RED_FLOATS  (4 * TILE_W)                 // 256 floats
#define SMEM_FLOATS (XS_FLOATS + WT_FLOATS + RED_FLOATS)
#define SMEM_BYTES  (SMEM_FLOATS * 4 + 256)      // + alignment slack

__global__ void __launch_bounds__(NTHREADS, 2)
conv_min_tanh2_tf32_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int N, int H, int W, int OH, int OW,
                           int tiles_per_row, int total_tiles)
{
    extern __shared__ unsigned char smem_raw[];
    uintptr_t base = (uintptr_t)smem_raw;
    base = (base + 255) & ~(uintptr_t)255;
    float* smem = reinterpret_cast<float*>(base);

    float* Xs  = smem;                 // [kw][c][kh][p]  (3 x 16 x 3 x 64)
    float* Wt  = smem + XS_FLOATS;     // [tap][c][oc]    (9 x 16 x 64)
    float* Red = Wt + WT_FLOATS;       // [q][p]          (4 x 64)
    float* Cs  = Xs;                   // [oc][p] 64x64 accumulator tile, aliases Xs

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int mb   = warp >> 1;        // pixel block 0..3
    const int nbp  = (warp & 1) * 2;   // this warp handles oc blocks nbp, nbp+1

    // One-time weight staging: Wt[(kh*3+kw)*1024 + c*64 + oc] = tf32(w[oc][c][kh][kw])
    for (int idx = tid; idx < C_OUT * C_IN * KSZ * KSZ; idx += NTHREADS) {
        int oc  = idx / (C_IN * 9);
        int rem = idx - oc * (C_IN * 9);
        int c   = rem / 9;
        int r9  = rem - c * 9;
        int kh  = r9 / 3;
        int kw  = r9 - kh * 3;
        Wt[(kh * 3 + kw) * (C_IN * C_OUT) + c * C_OUT + oc] =
            wmma::__float_to_tf32(w[idx]);
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int n    = tile / (OH * tiles_per_row);
        const int rem  = tile - n * (OH * tiles_per_row);
        const int oh   = rem / tiles_per_row;
        const int ow0  = (rem - oh * tiles_per_row) * TILE_W;

        // ---- Stage input: rows oh..oh+2, cols ow0..ow0+65, all 16 channels ----
        for (int idx = tid; idx < C_IN * KSZ * (TILE_W + 2); idx += NTHREADS) {
            const int c  = idx / (KSZ * (TILE_W + 2));           // /198
            const int r  = idx - c * (KSZ * (TILE_W + 2));
            const int kh = r / (TILE_W + 2);                     // /66
            const int j  = r - kh * (TILE_W + 2);
            const int col = ow0 + j;
            float v = 0.f;
            if (col < W) {
                v = x[(((size_t)n * C_IN + c) * H + (oh + kh)) * W + col];
            }
            v = wmma::__float_to_tf32(v);
            #pragma unroll
            for (int kw = 0; kw < KSZ; ++kw) {
                const int p = j - kw;
                if (p >= 0 && p < TILE_W) {
                    Xs[kw * SLAB + c * (KSZ * TILE_W) + kh * TILE_W + p] = v;
                }
            }
        }
        __syncthreads();

        // ---- Implicit GEMM: each warp computes 2 fragments (16x16 each) ----
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        #pragma unroll
        for (int kh = 0; kh < KSZ; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < KSZ; ++kw) {
                const int tap = kh * KSZ + kw;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b0, b1;

                    wmma::load_matrix_sync(a, Xs + kw * SLAB + (8 * s) * (KSZ * TILE_W) + kh * TILE_W + mb * 16,
                                           KSZ * TILE_W);
                    wmma::load_matrix_sync(b0, Wt + tap * (C_IN * C_OUT) + (8 * s) * C_OUT + nbp * 16, C_OUT);
                    wmma::load_matrix_sync(b1, Wt + tap * (C_IN * C_OUT) + (8 * s) * C_OUT + (nbp + 1) * 16, C_OUT);

                    wmma::mma_sync(acc0, a, b0, acc0);
                    wmma::mma_sync(acc1, a, b1, acc1);
                }
            }
        }

        // All warps must finish reading Xs before Cs (aliasing Xs) is written.
        __syncthreads();

        // Store accumulators to Cs[oc][p] (col-major fragment store, ldm = 64)
        wmma::store_matrix_sync(Cs + (nbp * 16) * TILE_W + mb * 16, acc0, TILE_W, wmma::mem_col_major);
        wmma::store_matrix_sync(Cs + ((nbp + 1) * 16) * TILE_W + mb * 16, acc1, TILE_W, wmma::mem_col_major);
        __syncthreads();

        // Partial channel-min: thread -> pixel p, channel quarter q (16 channels each)
        {
            const int p = tid & 63;
            const int q = tid >> 6;
            float m = INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int oc = q * 16 + j;
                m = fminf(m, Cs[oc * TILE_W + p] + bias[oc]);
            }
            Red[q * TILE_W + p] = m;
        }
        __syncthreads();

        if (tid < TILE_W) {
            const float m = fminf(fminf(Red[tid], Red[TILE_W + tid]),
                                  fminf(Red[2 * TILE_W + tid], Red[3 * TILE_W + tid]));
            const float t = tanhf(tanhf(m));
            const int ow = ow0 + tid;
            if (ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = t;
            }
        }
        __syncthreads();
    }
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == C_IN, "x must be [N,16,H,W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == C_OUT && w.size(1) == C_IN &&
                w.size(2) == KSZ && w.size(3) == KSZ, "w must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == C_OUT, "bias must have 64 elements");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - KSZ + 1;
    const int OW = W - KSZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int tiles_per_row = (OW + TILE_W - 1) / TILE_W;
    const int total_tiles = N * OH * tiles_per_row;
    if (total_tiles == 0) return out;

    int dev = 0;
    cudaGetDevice(&dev);
    int sms = 1;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = total_tiles < 2 * sms ? total_tiles : 2 * sms;

    cudaFuncSetAttribute((const void*)conv_min_tanh2_tf32_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_tanh2_tf32_kernel<<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, H, W, OH, OW, tiles_per_row, total_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_ops = load_inline(
    name="fused_conv_min_tanh2_tf32",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, valid) followed by channel-wise min with bias, then tanh(tanh(.)),
    all fused into one custom TF32 tensor-core kernel that reads the NCHW input
    directly and never materializes the conv output.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        w = self.conv.weight.contiguous()
        b = self.conv.bias.contiguous()
        return self.fused.conv_min_tanh2_cuda(x, w, b)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
