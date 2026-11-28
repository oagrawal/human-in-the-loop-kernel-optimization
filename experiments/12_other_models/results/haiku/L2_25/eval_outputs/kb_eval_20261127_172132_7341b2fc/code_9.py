import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <mma.h>
#include <math.h>

#define BLOCK 256

// ---------------- Convolution as TF32 WMMA implicit GEMM ----------------
// GEMM view: C[co, pix] = sum_k Wp[co, k] * patch[k, pix]
//   co  in [0, Cout)                      (M, tiled by CV_BM = 32)
//   pix in [0, N*Ho*Wo)                   (N-dim, tiled by CV_BN = 64)
//   k   in [0, K_pad), K = Cin*kh*kw       (K-dim, tiled by CV_BK = 32)
// Output is written directly as y[n, co, ho, wo] (NCHW).

#define CV_BM 32
#define CV_BN 64
#define CV_BK 32
#define CV_THREADS 128
#define CV_LDA (CV_BK + 4)              // 36 floats per A row
#define CV_LDB (CV_BN + 4)              // 68 floats per B row (also C row)
#define CV_A_SZ (CV_BM * CV_LDA)        // 1152 floats
#define CV_B_SZ (CV_BK * CV_LDB)        // 2176 floats

__global__ void __launch_bounds__(CV_THREADS)
conv_wmma_tf32_kernel(const float* __restrict__ x,
                      const float* __restrict__ wp,
                      float* __restrict__ y,
                      int N, int Cin, int H, int W,
                      int kh, int kw, int Ho, int Wo,
                      int Cout, int K, int K_pad)
{
    using namespace nvcuda;
    extern __shared__ __align__(128) float smem[];
    float* As = smem;                       // [CV_BM][CV_LDA]
    float* Bs = smem + CV_A_SZ;             // [CV_BK][CV_LDB], reused as C tile
    int* pixoff = reinterpret_cast<int*>(smem + CV_A_SZ + CV_B_SZ);  // [CV_BN]
    int* koff   = pixoff + CV_BN;                                    // [K_pad]

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int warp_m = warp >> 1;           // 0..1 -> 16 output channels each
    const int warp_n = warp & 1;            // 0..1 -> 32 pixels each (two 16-wide frags)

    const int pix0 = blockIdx.x * CV_BN;
    const int co0  = blockIdx.y * CV_BM;

    const int P         = Ho * Wo;
    const int total_pix = N * P;
    const int HW        = H * W;
    const int khkw      = kh * kw;

    // Per-block lookup tables (computed once).
    if (tid < CV_BN) {
        int q = pix0 + tid;
        int off = -1;
        if (q < total_pix) {
            int n  = q / P;
            int p  = q - n * P;
            int ho = p / Wo;
            int wo = p - ho * Wo;
            off = n * Cin * HW + ho * W + wo;
        }
        pixoff[tid] = off;
    }
    for (int k = tid; k < K_pad; k += CV_THREADS) {
        int off = -1;
        if (k < K) {
            int ci = k / khkw;
            int r  = k - ci * khkw;
            int dh = r / kw;
            int dw = r - dh * kw;
            off = ci * HW + dh * W + dw;
        }
        koff[k] = off;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    const int jb = tid & 63;     // pixel column this thread gathers
    const int kb = tid >> 6;     // 0 or 1 : k-row parity this thread gathers
    const int myoff = pixoff[jb];

    for (int k0 = 0; k0 < K_pad; k0 += CV_BK) {
        // ---- A tile: weights W[co0:co0+32, k0:k0+32] (float4 loads) ----
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int i  = tid + it * CV_THREADS;   // 0..255
            int r  = i >> 3;                  // local co row
            int c4 = i & 7;                   // float4 column within 32 k
            int co = co0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (co < Cout) {
                v = *reinterpret_cast<const float4*>(wp + (size_t)co * K_pad + k0 + c4 * 4);
            }
            *reinterpret_cast<float4*>(As + r * CV_LDA + c4 * 4) = v;
        }

        // ---- B tile: implicit im2col patch[k0:k0+32, pix0:pix0+64] ----
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int kk = kb + 2 * it;             // 0..31
            int ko = koff[k0 + kk];
            float v = 0.f;
            if (myoff >= 0 && ko >= 0) {
                v = x[myoff + ko];
            }
            Bs[kk * CV_LDB + jb] = v;
        }
        __syncthreads();

        // ---- Tensor-core TF32 MMA over the 32-deep K step ----
        #pragma unroll
        for (int ks = 0; ks < CV_BK; ks += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b0;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b1;

            wmma::load_matrix_sync(a,  As + warp_m * 16 * CV_LDA + ks, CV_LDA);
            wmma::load_matrix_sync(b0, Bs + ks * CV_LDB + warp_n * 32,      CV_LDB);
            wmma::load_matrix_sync(b1, Bs + ks * CV_LDB + warp_n * 32 + 16, CV_LDB);

            #pragma unroll
            for (int t = 0; t < a.num_elements; ++t)  a.x[t]  = wmma::__float_to_tf32(a.x[t]);
            #pragma unroll
            for (int t = 0; t < b0.num_elements; ++t) b0.x[t] = wmma::__float_to_tf32(b0.x[t]);
            #pragma unroll
            for (int t = 0; t < b1.num_elements; ++t) b1.x[t] = wmma::__float_to_tf32(b1.x[t]);

            wmma::mma_sync(c0, a, b0, c0);
            wmma::mma_sync(c1, a, b1, c1);
        }
        __syncthreads();
    }

    // ---- Epilogue: accumulators -> smem (reuse B region) -> coalesced NCHW store ----
    float* Cs = Bs;   // [CV_BM][CV_LDB]
    wmma::store_matrix_sync(Cs + warp_m * 16 * CV_LDB + warp_n * 32,      c0, CV_LDB, wmma::mem_row_major);
    wmma::store_matrix_sync(Cs + warp_m * 16 * CV_LDB + warp_n * 32 + 16, c1, CV_LDB, wmma::mem_row_major);
    __syncthreads();

    {
        const int jj = tid & 63;
        const int q  = pix0 + jj;
        if (q < total_pix) {
            int n = q / P;
            int p = q - n * P;
            size_t base = (size_t)n * Cout * P + p;
            int rb = tid >> 6;
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int r  = rb + 2 * it;
                int co = co0 + r;
                if (co < Cout) {
                    y[base + (size_t)co * P] = Cs[r * CV_LDB + jj];
                }
            }
        }
    }
}

torch::Tensor conv2d_wmma_tf32(torch::Tensor x, torch::Tensor w_pad,
                               int Cout, int kh, int kw) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.dim() == 4,
                "x must be a contiguous 4-D CUDA float32 tensor");
    TORCH_CHECK(w_pad.is_cuda() && w_pad.is_contiguous() && w_pad.scalar_type() == torch::kFloat32 && w_pad.dim() == 2,
                "w_pad must be a contiguous 2-D CUDA float32 tensor");

    const int N   = x.size(0);
    const int Cin = x.size(1);
    const int H   = x.size(2);
    const int W   = x.size(3);
    const int Ho  = H - kh + 1;
    const int Wo  = W - kw + 1;
    TORCH_CHECK(Ho > 0 && Wo > 0, "kernel larger than input");

    const int K     = Cin * kh * kw;
    const int K_pad = (K + CV_BK - 1) / CV_BK * CV_BK;
    TORCH_CHECK(w_pad.size(0) == Cout && w_pad.size(1) == K_pad,
                "w_pad must be [Cout, K_pad] with K_pad a multiple of 32");

    auto y = torch::empty({N, Cout, Ho, Wo}, x.options());
    const int P = Ho * Wo;
    const int total_pix = N * P;
    if (total_pix == 0 || Cout == 0) return y;

    const size_t smem = sizeof(float) * (CV_A_SZ + CV_B_SZ) + sizeof(int) * (CV_BN + K_pad);
    TORCH_CHECK(smem <= 48 * 1024, "shared memory requirement too large for this convolution");

    dim3 grid((total_pix + CV_BN - 1) / CV_BN, (Cout + CV_BM - 1) / CV_BM);
    auto stream = at::cuda::getCurrentCUDAStream();

    conv_wmma_tf32_kernel<<<grid, CV_THREADS, smem, stream>>>(
        x.data_ptr<float>(), w_pad.data_ptr<float>(), y.data_ptr<float>(),
        N, Cin, H, W, kh, kw, Ho, Wo, Cout, K, K_pad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// ---------------- Fused bias + min over channels + tanh(tanh) ----------------

// Vectorized path (H*W % 4 == 0).
__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

__global__ void fused_bias_min_tanh_vec4_kernel(const float4* __restrict__ y4,
                                                const float* __restrict__ bias,
                                                float4* __restrict__ out4,
                                                int C, int HW4, int total4) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;

    int n  = idx / HW4;
    int p4 = idx - n * HW4;
    const float4* base = y4 + (size_t)n * C * HW4 + p4;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float4 v = base[(size_t)c * HW4];
        float b = sbias[c];
        m.x = fminf(m.x, v.x + b);
        m.y = fminf(m.y, v.y + b);
        m.z = fminf(m.z, v.z + b);
        m.w = fminf(m.w, v.w + b);
    }

    float4 r;
    r.x = tanh2(m.x);
    r.y = tanh2(m.y);
    r.z = tanh2(m.z);
    r.w = tanh2(m.w);
    out4[idx] = r;
}

// Scalar path for arbitrary H*W.
__global__ void fused_bias_min_tanh_scalar_kernel(const float* __restrict__ y,
                                                  const float* __restrict__ bias,
                                                  float* __restrict__ out,
                                                  int C, int HW, int total) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;
    const float* base = y + (size_t)n * C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        m = fminf(m, base[(size_t)c * HW] + sbias[c]);
    }
    out[idx] = tanh2(m);
}

torch::Tensor fused_bias_min_tanh(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.scalar_type() == torch::kFloat32,
                "y must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;
    const int total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const size_t smem = (size_t)C * sizeof(float);

    if (HW % 4 == 0) {
        const int HW4 = HW / 4;
        const int total4 = N * HW4;
        const int blocks = (total4 + BLOCK - 1) / BLOCK;
        fused_bias_min_tanh_vec4_kernel<<<blocks, BLOCK, smem, stream>>>(
            reinterpret_cast<const float4*>(y.data_ptr<float>()),
            bias.data_ptr<float>(),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            C, HW4, total4);
    } else {
        const int blocks = (total + BLOCK - 1) / BLOCK;
        fused_bias_min_tanh_scalar_kernel<<<blocks, BLOCK, smem, stream>>>(
            y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
            C, HW, total);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = """
torch::Tensor conv2d_wmma_tf32(torch::Tensor x, torch::Tensor w_pad, int Cout, int kh, int kw);
torch::Tensor fused_bias_min_tanh(torch::Tensor y, torch::Tensor bias);
"""

_ext = load_inline(
    name="conv_wmma_tf32_fused_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["conv2d_wmma_tf32", "fused_bias_min_tanh"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution (explicit TF32 tensor-core implicit GEMM, bias applied later)
    followed by a fused CUDA kernel computing:
        min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        Cout, Cin, kh, kw = self.conv.weight.shape
        K = Cin * kh * kw
        K_pad = (K + 31) // 32 * 32
        w = self.conv.weight.reshape(Cout, K)
        if K_pad != K:
            w = F.pad(w, (0, K_pad - K))
        w = w.contiguous()
        y = _ext.conv2d_wmma_tf32(x.contiguous(), w, Cout, kh, kw)
        return _ext.fused_bias_min_tanh(y, self.conv.bias.contiguous())
