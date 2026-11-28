import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (CIN=16 -> COUT=64) as a TF32 WMMA implicit GEMM,
# with the epilogue computing min_c(y[c] + b[c]) followed by tanh(tanh(.)).
# The 64-channel conv output never leaves the chip.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN 16
#define KS 3
#define KDIM 144        // CIN*KS*KS  (GEMM K dimension)
#define COUT 64         // GEMM N dimension (fits one tile)
#define BM 64           // output pixels per block (GEMM M tile)
#define NTHREADS 128    // 4 warps; each warp owns 16 pixels x 64 channels
#define LDA_S 148       // sA row stride in floats (multiple of 4, padded)
#define LDB_S 68        // sB / sC row stride in floats (multiple of 4, padded)

__global__ void __launch_bounds__(NTHREADS, 2)
conv3x3_min_bias_tanh2_wmma_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,      // [COUT][KDIM]
                                   const float* __restrict__ bias,   // [COUT]
                                   float* __restrict__ out,          // [N,1,Ho,Wo]
                                   int N, int H, int W, int Ho, int Wo, int npix)
{
    extern __shared__ __align__(128) float smem[];
    float* sA = smem;                    // [BM][LDA_S]  im2col tile (TF32), reused as sC
    float* sB = smem + BM * LDA_S;       // [KDIM][LDB_S] weights (TF32)
    float* sC = sA;                      // [BM][LDB_S] accumulator staging (aliases sA)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int blockP0 = blockIdx.x * BM;

    // ---- Stage im2col tile of x into sA ----
    // Thread t handles pixel p = t & 63 and k = (t >> 6) + 2*j, so that a warp
    // reads 32 consecutive ow positions of the same (ci,kh,kw): coalesced.
    const int p    = tid & 63;
    const int kofs = tid >> 6;           // 0 or 1 (NTHREADS / BM = 2)
    const int pg   = blockP0 + p;
    const bool valid = pg < npix;

    int n = 0, oh = 0, ow = 0;
    if (valid) {
        const int HoWo = Ho * Wo;
        n = pg / HoWo;
        const int rem = pg - n * HoWo;
        oh = rem / Wo;
        ow = rem - oh * Wo;
    }
    const size_t HW = (size_t)H * W;
    const float* xbase = x + (size_t)n * CIN * HW + (size_t)oh * W + ow;

    for (int k = kofs; k < KDIM; k += NTHREADS / BM) {
        float v = 0.0f;
        if (valid) {
            const int ci = k / (KS * KS);
            const int r  = k - ci * (KS * KS);
            const int kh = r / KS;
            const int kw = r - kh * KS;
            v = __ldg(xbase + (size_t)ci * HW + kh * W + kw);
        }
        sA[p * LDA_S + k] = wmma::__float_to_tf32(v);
    }

    // ---- Stage weights into sB as [k][co] (TF32) ----
    for (int idx = tid; idx < COUT * KDIM; idx += NTHREADS) {
        const int co = idx / KDIM;
        const int k  = idx - co * KDIM;
        sB[k * LDB_S + co] = wmma::__float_to_tf32(__ldg(w + idx));
    }
    __syncthreads();

    // ---- Tensor Core GEMM: each warp computes 16 pixels x 64 channels ----
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

#pragma unroll 2
    for (int ks = 0; ks < KDIM / 8; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, sA + warp * 16 * LDA_S + ks * 8, LDA_S);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
            wmma::load_matrix_sync(b_frag, sB + ks * 8 * LDB_S + j * 16, LDB_S);
            wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
        }
    }

    // All warps must be done reading sA before it is overwritten by sC.
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(sC + warp * 16 * LDB_S + j * 16, acc[j], LDB_S, wmma::mem_row_major);
    }
    __syncthreads();

    // ---- Fused epilogue: min over channels of (y + bias), then tanh(tanh(.)) ----
    // Two threads per pixel, each covering 32 channels; combine with a shuffle.
    const int ep = tid >> 1;             // pixel within tile 0..63
    const int half = tid & 1;
    const float* crow = sC + ep * LDB_S + half * 32;
    const float* brow = bias + half * 32;

    float m = INFINITY;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        m = fminf(m, crow[c] + __ldg(brow + c));
    }
    m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));

    if (half == 0) {
        const int outp = blockP0 + ep;
        if (outp < npix) {
            out[outp] = tanhf(tanhf(m));
        }
    }
}

torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda(), "all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == KS && w.size(3) == KS, "w must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int N  = (int)x.size(0);
    const int H  = (int)x.size(2);
    const int W  = (int)x.size(3);
    const int Ho = H - KS + 1;
    const int Wo = W - KS + 1;
    TORCH_CHECK(Ho > 0 && Wo > 0, "input too small for 3x3 kernel");

    const int npix = N * Ho * Wo;
    auto out = torch::empty({N, 1, Ho, Wo}, x.options());
    if (npix == 0) return out;

    const size_t smem_bytes = (size_t)(BM * LDA_S + KDIM * LDB_S) * sizeof(float);  // ~77 KB
    cudaFuncSetAttribute(conv3x3_min_bias_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    const int grid = (npix + BM - 1) / BM;
    auto stream = at::cuda::getCurrentCUDAStream();

    conv3x3_min_bias_tanh2_wmma_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, H, W, Ho, Wo, npix);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv3x3_min_bias_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv3x3_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, valid) followed by channel-wise min over (conv + bias) and
    double tanh. The convolution is computed as a TF32 tensor-core implicit GEMM
    inside a single fused CUDA kernel, so the 64-channel conv output is never
    written to global memory and no layout conversions are needed.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        weight = self.conv.weight.contiguous()
        bias = self.conv.bias.contiguous()
        return self.fused.conv3x3_min_bias_tanh2_cuda(x, weight, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
