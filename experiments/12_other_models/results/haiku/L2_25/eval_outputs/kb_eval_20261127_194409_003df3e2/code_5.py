import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (NCHW fp32 input, TF32 tensor cores via WMMA, FP32 accumulate)
# implemented as an implicit GEMM, followed by bias add, channel-wise min,
# and double tanh, all in the epilogue. The conv output never touches DRAM.
#
# Tile: 2 output rows x 32 output cols = 64 pixels per block iteration, 4 warps.
# Each warp owns 16 pixels (one WMMA M block) and all 64 output channels.
# GEMM dims: M = 64 pixels, N = 64 out channels, K = 16*3*3 = 144 (18 k-steps of 8).
# The weight matrix (144 x 64, TF32-rounded) and bias are staged once per persistent block.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN 16
#define COUT 64
#define KSZ 3
#define KGEMM 144          // CIN * KSZ * KSZ
#define TILE_H 2
#define TILE_W 32
#define TILE_P 64          // TILE_H * TILE_W pixels per tile
#define NTHREADS 128       // 4 warps
#define LDW 72             // sW row stride (floats), layout [KGEMM][LDW]
#define LDA 148            // sA row stride (floats), layout [TILE_P][LDA]
#define LDC 68             // sAcc row stride (floats), aliases sA, layout [TILE_P][LDC]

#define SMEM_W_FLOATS (KGEMM * LDW)          // 10368
#define SMEM_A_FLOATS (TILE_P * LDA)         // 9472
#define SMEM_B_FLOATS COUT                   // 64
#define SMEM_BYTES ((SMEM_W_FLOATS + SMEM_A_FLOATS + SMEM_B_FLOATS) * sizeof(float))

__global__ void __launch_bounds__(NTHREADS)
conv_min_tanh2_wmma_kernel(const float* __restrict__ x,
                           const float* __restrict__ weight,   // [COUT][KGEMM]
                           const float* __restrict__ bias,     // [COUT]
                           float* __restrict__ out,            // [N][OH][OW]
                           int N, int H, int W, int OH, int OW,
                           int tiles_h, int tiles_w, int num_tiles) {
    extern __shared__ __align__(128) float smem[];
    float* sW = smem;                       // [KGEMM][LDW]  (TF32-rounded, k-major)
    float* sA = smem + SMEM_W_FLOATS;       // [TILE_P][LDA] (A tile / reused as sAcc)
    float* sB = sA + SMEM_A_FLOATS;         // [COUT] bias

    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    // Stage transposed, TF32-rounded weights: sW[k][n] = tf32(weight[n][k]).
    for (int i = tid; i < COUT * KGEMM; i += NTHREADS) {
        const int n = i / KGEMM;
        const int k = i - n * KGEMM;
        sW[k * LDW + n] = wmma::__float_to_tf32(weight[i]);
    }
    for (int c = tid; c < COUT; c += NTHREADS) {
        sB[c] = bias[c];
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int n = tile / (tiles_h * tiles_w);
        const int rem = tile - n * (tiles_h * tiles_w);
        const int th = rem / tiles_w;
        const int tw = rem - th * tiles_w;
        const int oh0 = th * TILE_H;
        const int ow0 = tw * TILE_W;

        // Build the A tile directly from NCHW global memory (L1 absorbs the halo reuse).
        // sA[p][k] = tf32(x[n, c, oh0 + r + kh, ow0 + cc + kw]),  k = c*9 + kh*3 + kw
        // Consecutive threads map to consecutive output columns -> coalesced reads.
        for (int idx = tid; idx < TILE_P * KGEMM; idx += NTHREADS) {
            const int p = idx & 63;
            const int k = idx >> 6;
            const int c = k / 9;
            const int rr = k - c * 9;
            const int kh = rr / 3;
            const int kw = rr - kh * 3;
            const int r = p >> 5;
            const int cc = p & 31;
            const int ih = oh0 + r + kh;
            const int iw = ow0 + cc + kw;
            float v = 0.f;
            if (ih < H && iw < W) {
                v = x[((n * CIN + c) * H + ih) * W + iw];
            }
            sA[p * LDA + k] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        // Mainloop: each warp computes a 16 x 64 slab of the 64 x 64 output.
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            wmma::fill_fragment(acc[nb], 0.0f);
        }

        #pragma unroll 2
        for (int ks = 0; ks < KGEMM / 8; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
            wmma::load_matrix_sync(a, sA + (warp * 16) * LDA + ks * 8, LDA);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                wmma::load_matrix_sync(b, sW + (ks * 8) * LDW + nb * 16, LDW);
                wmma::mma_sync(acc[nb], a, b, acc[nb]);
            }
        }
        // All warps must finish reading sA before it is overwritten by the accumulators.
        __syncthreads();

        // Epilogue part 1: spill accumulators into sAcc (aliases sA, stride LDC).
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            wmma::store_matrix_sync(sA + (warp * 16) * LDC + nb * 16, acc[nb], LDC,
                                    wmma::mem_row_major);
        }
        __syncthreads();

        // Epilogue part 2: one thread per pixel. min_c(acc + bias), then tanh(tanh(.)).
        // Rotated channel order (c + tid) & 63 makes the 32 lanes hit distinct banks.
        if (tid < TILE_P) {
            const float* row = sA + tid * LDC;
            float m = __int_as_float(0x7f800000);  // +inf
            for (int c = 0; c < COUT; ++c) {
                const int cp = (c + tid) & 63;
                m = fminf(m, row[cp] + sB[cp]);
            }
            const int r = tid >> 5;
            const int cc = tid & 31;
            const int oh = oh0 + r;
            const int ow = ow0 + cc;
            if (oh < OH && ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
            }
        }
        // Protect sA/sAcc before the next tile's A-build.
        __syncthreads();
    }
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "conv_min_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "conv_min_tanh2: weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "conv_min_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_min_tanh2: x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "conv_min_tanh2: weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "conv_min_tanh2: bias must be float32");
    TORCH_CHECK(x.dim() == 4, "conv_min_tanh2: x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.is_contiguous(), "conv_min_tanh2: x must be contiguous (NCHW)");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == COUT && weight.size(1) == CIN &&
                weight.size(2) == KSZ && weight.size(3) == KSZ,
                "conv_min_tanh2: weight must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "conv_min_tanh2: bias must have 64 elements");

    const int N = (int)x.size(0);
    const int C = (int)x.size(1);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    TORCH_CHECK(C == CIN, "conv_min_tanh2: input channels must be 16");

    const int OH = H - (KSZ - 1);
    const int OW = W - (KSZ - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "conv_min_tanh2: input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int tiles_h = (OH + TILE_H - 1) / TILE_H;
    const int tiles_w = (OW + TILE_W - 1) / TILE_W;
    const int num_tiles = N * tiles_h * tiles_w;
    if (num_tiles == 0) return out;

    int dev = 0;
    cudaGetDevice(&dev);
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);

    cudaFuncSetAttribute(conv_min_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    cudaFuncSetAttribute(conv_min_tanh2_wmma_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    const int grid = num_tiles < 2 * num_sms ? num_tiles : 2 * num_sms;
    auto stream = at::cuda::getCurrentCUDAStream();

    conv_min_tanh2_wmma_kernel<<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, H, W, OH, OW, tiles_h, tiles_w, num_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv_min_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, valid) + channel-wise min with bias + double tanh, computed in one
    WMMA TF32 implicit-GEMM kernel. The conv output is never materialized.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.conv_min_tanh2_cuda(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
