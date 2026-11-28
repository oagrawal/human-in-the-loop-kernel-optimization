```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused ConvTranspose3d (stride 2, pad 1, output_pad 1, k=3, Cin=32, Cout=64, 16^3 -> 32^3)
# + bias + residual add + HardSwish-multiply.
#
# Parity decomposition: output o = 2m + p per spatial dim.
#   p = 0: o = 2m   <- input i = m,   tap k = 1
#   p = 1: o = 2m+1 <- input i = m+1, tap k = 0  and  input i = m, tap k = 2
# (input index 16 is out of range and treated as zero)
#
# Each block handles one batch sample and one 8x8x8 output tile (4x4x4 m-positions per phase).
# It stages a 5x5x5x32 input halo in shared memory once, then for each of the 8 phases runs
# an implicit GEMM (M=64 positions, N=64 channels, K=32 channels per tap) on TF32 tensor cores
# via WMMA, accumulating in FP32. The epilogue applies bias, residual add and
# t * hardswish(t) directly from the accumulators, so the conv output is never materialized.

fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <ATen/cuda/CUDAContext.h>

#define CI 32
#define CO 64
#define IN_S 16
#define OUT_S 32
#define RS 125     // 5x5x5 input halo per tile
#define AS 36      // A_s row stride (multiple of 4, padded)
#define BS 72      // B_s row stride (multiple of 4, padded)

__device__ __forceinline__ void tap_info(int par, int j, int &delta, int &kk) {
    if (par == 0) { delta = 0; kk = 1; }
    else if (j == 0) { delta = 1; kk = 0; }
    else { delta = 0; kk = 2; }
}

__global__ void __launch_bounds__(128)
convt3d_hs_kernel(const float* __restrict__ x,      // [N][32][16][16][16]
                  const float* __restrict__ wt,     // [27][32][64]  (tap, ci, co)
                  const float* __restrict__ bias,   // [64]
                  const float* __restrict__ add_in, // [N][64][32][32][32]
                  float* __restrict__ out)          // [N][64][32][32][32]
{
    namespace wmma = nvcuda::wmma;

    __shared__ float xs[CI * RS];                 // input halo [ci][r]
    __shared__ __align__(128) float buf[4608];    // A_s | B_s, aliased by C_s

    float* A_s = buf;            // 64 x AS
    float* B_s = buf + 2304;     // 32 x BS  (2304 = 64*36)
    float* C_s = buf;            // 64 x 64, column-major [co][m]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    const int b  = blockIdx.x;
    const int n  = b >> 6;
    const int t  = b & 63;
    const int ad = t >> 4, ah = (t >> 2) & 3, aw = t & 3;
    const int bd = 4 * ad, bh = 4 * ah, bw = 4 * aw;   // input halo origin

    // ---- stage input halo (zero outside the valid input range) ----
    for (int e = tid; e < CI * RS; e += 128) {
        int ci = e / RS;
        int r  = e - ci * RS;
        int i  = r / 25;
        int j  = (r / 5) % 5;
        int k  = r % 5;
        int gi = bd + i, gj = bh + j, gk = bw + k;
        float v = 0.0f;
        if (gi < IN_S && gj < IN_S && gk < IN_S) {
            size_t idx = ((size_t)(n * CI + ci) * IN_S + gi) * (IN_S * IN_S) + gj * IN_S + gk;
            v = x[idx];
        }
        xs[e] = v;
    }
    __syncthreads();

    for (int p = 0; p < 8; ++p) {
        const int pd = (p >> 2) & 1, ph = (p >> 1) & 1, pw = p & 1;
        const int cntd = pd ? 2 : 1, cnth = ph ? 2 : 1, cntw = pw ? 2 : 1;

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) wmma::fill_fragment(acc[ni], 0.0f);

        for (int jd = 0; jd < cntd; ++jd) {
            int dd, kd; tap_info(pd, jd, dd, kd);
            for (int jh = 0; jh < cnth; ++jh) {
                int dh, kh; tap_info(ph, jh, dh, kh);
                for (int jw = 0; jw < cntw; ++jw) {
                    int dw, kw; tap_info(pw, jw, dw, kw);
                    const int tap  = kd * 9 + kh * 3 + kw;
                    const int roff = dd * 25 + dh * 5 + dw;

                    // A tile: A_s[m][ci] = xs[ci][(mi+dd)*25 + (mj+dh)*5 + (mk+dw)]
                    for (int e = tid; e < 64 * CI; e += 128) {
                        int m  = e >> 5;
                        int ci = e & 31;
                        int mi = m >> 4, mj = (m >> 2) & 3, mk = m & 3;
                        int r  = mi * 25 + mj * 5 + mk + roff;
                        A_s[m * AS + ci] = xs[ci * RS + r];
                    }
                    // B tile: B_s[ci][co] = wt[tap][ci][co]
                    for (int e = tid; e < CI * CO; e += 128) {
                        int ci = e >> 6;
                        int co = e & 63;
                        B_s[ci * BS + co] = wt[(tap * CI + ci) * CO + co];
                    }
                    __syncthreads();

#pragma unroll
                    for (int ki = 0; ki < 4; ++ki) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
                        wmma::load_matrix_sync(af, A_s + warp * 16 * AS + ki * 8, AS);
#pragma unroll
                        for (int q = 0; q < af.num_elements; ++q)
                            af.x[q] = wmma::__float_to_tf32(af.x[q]);
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
                            wmma::load_matrix_sync(bf, B_s + ki * 8 * BS + ni * 16, BS);
#pragma unroll
                            for (int q = 0; q < bf.num_elements; ++q)
                                bf.x[q] = wmma::__float_to_tf32(bf.x[q]);
                            wmma::mma_sync(acc[ni], af, bf, acc[ni]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Store accumulators to smem as C_s[co][m] (column-major, ldm = 64)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            wmma::store_matrix_sync(C_s + ni * 16 * 64 + warp * 16, acc[ni], 64, wmma::mem_col_major);
        __syncthreads();

        // Fused epilogue: t = conv + bias + add; out = t * hardswish(t)
        for (int e = tid; e < 64 * CO; e += 128) {
            int m  = e & 63;
            int co = e >> 6;
            int mi = m >> 4, mj = (m >> 2) & 3, mk = m & 3;
            int od = 8 * ad + 2 * mi + pd;
            int oh = 8 * ah + 2 * mj + ph;
            int ow = 8 * aw + 2 * mk + pw;
            size_t idx = ((size_t)(n * CO + co) * OUT_S + od) * (OUT_S * OUT_S) + oh * OUT_S + ow;
            float tv = C_s[co * 64 + m];
            float tt = tv + bias[co] + add_in[idx];
            float clamped = fminf(fmaxf(tt