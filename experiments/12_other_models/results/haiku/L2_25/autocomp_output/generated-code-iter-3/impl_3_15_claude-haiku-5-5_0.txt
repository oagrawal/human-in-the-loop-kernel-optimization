import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# TF32 tensor-core implicit-GEMM convolution (WMMA, 16x16x8, FP32 storage).
#   M = N*OH*OW output pixels, N = 64 output channels, K = Cin*KS*KS.
#   Block: 256 threads = 8 warps, 128 consecutive output pixels per block.
#   Each warp owns 16 pixels x 64 channels (four 16x16 accumulators).
#   A (im2col) is built on the fly in double-buffered shared memory, K in chunks of 8.
#   Weights [K][64] are staged once per block in shared memory (rounded to TF32).
# ---------------------------------------------------------------------------
conv_tf32_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define CONV_BM 128
#define CONV_COUT 64
#define CONV_KMAX 144
#define CONV_BK 8
#define CONV_AS_LD 132   // 128 + 4 pad (ldm multiple of 4 floats)
#define CONV_BS_LD 68    // 64 + 4 pad
#define CONV_STG_LD 136  // staging leading dim for epilogue

__device__ __forceinline__ float load_a_elem(const float* __restrict__ x,
                                             int xbase, bool valid, int k,
                                             int KS, int KK, int W, int HW) {
    if (!valid) return 0.f;
    int ci = k / KK;
    int rem = k - ci * KK;
    int kh = rem / KS;
    int kw = rem - kh * KS;
    return x[xbase + ci * HW + kh * W + kw];
}

__global__ void __launch_bounds__(256) conv_tf32_wmma_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w2,
    float* __restrict__ y,
    int C, int H, int W, int KS, int OH, int OW, int K, int total)
{
    __shared__ __align__(128) float Bs[CONV_KMAX * CONV_BS_LD];   // 144*68 floats
    __shared__ __align__(128) float As[2][CONV_BK * CONV_AS_LD];  // 2*8*132 floats

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int blockPix0 = blockIdx.x * CONV_BM;

    // Stage weights (K x 64) into shared memory, rounded to TF32.
    for (int idx = tid; idx < K * CONV_COUT; idx += 256) {
        int r = idx / CONV_COUT;
        int c = idx - r * CONV_COUT;
        Bs[r * CONV_BS_LD + c] = wmma::__float_to_tf32(w2[idx]);
    }

    // Loader mapping: thread handles fixed pixel ml, and k-rows kq + 2*i.
    const int ml = tid & 127;
    const int kq = tid >> 7;
    const int pix = blockPix0 + ml;
    const bool valid = pix < total;
    const int OHW = OH * OW;
    const int HW = H * W;
    const int KK = KS * KS;

    int xbase = 0;
    if (valid) {
        int n = pix / OHW;
        int r = pix - n * OHW;
        int oh = r / OW;
        int ow = r - oh * OW;
        xbase = n * C * HW + oh * W + ow;
    }

    const int nchunks = K / CONV_BK;

    float areg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int kl = kq + 2 * i;
        areg[i] = load_a_elem(x, xbase, valid, kl, KS, KK, W, HW);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const int buf = chunk & 1;

        // Store prefetched A values (TF32-rounded) into shared memory: As[k][m].
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int kl = kq + 2 * i;
            As[buf][kl * CONV_AS_LD + ml] = wmma::__float_to_tf32(areg[i]);
        }
        __syncthreads();

        // Prefetch next chunk's A values from global memory while computing.
        if (chunk + 1 < nchunks) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int kl = kq + 2 * i;
                areg[i] = load_a_elem(x, xbase, valid,
                                      (chunk + 1) * CONV_BK + kl,
                                      KS, KK, W, HW);
            }
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a;
        wmma::load_matrix_sync(a, &As[buf][warp * 16], CONV_AS_LD);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
            wmma::load_matrix_sync(b, &Bs[chunk * CONV_BK * CONV_BS_LD + j * 16], CONV_BS_LD);
            wmma::mma_sync(acc[j], a, b, acc[j]);
        }
    }

    // Epilogue: stage accumulators as [64 channels][128 pixels] in (reused) Bs memory.
    __syncthreads();
    float* stage = Bs;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(stage + (j * 16) * CONV_STG_LD + warp * 16,
                                acc[j], CONV_STG_LD, wmma::mem_col_major);
    }
    __syncthreads();

    // Coalesced write of y[n, c, oh, ow]: consecutive threads along pixels.
    for (int idx = tid; idx < CONV_COUT * CONV_BM; idx += 256) {
        int c = idx >> 7;
        int ml2 = idx & 127;
        int p = blockPix0 + ml2;
        if (p < total) {
            int n = p / OHW;
            int r = p - n * OHW;
            y[((size_t)n * CONV_COUT + c) * OHW + r] = stage[c * CONV_STG_LD + ml2];
        }
    }
}

torch::Tensor conv_tf32_cuda(torch::Tensor x, torch::Tensor w2, int ks) {
    TORCH_CHECK(x.is_cuda(), "conv_tf32: x must be a CUDA tensor");
    TORCH_CHECK(w2.is_cuda(), "conv_tf32: w2 must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_tf32: x must be float32");
    TORCH_CHECK(w2.scalar_type() == torch::kFloat32, "conv_tf32: w2 must be float32");
    TORCH_CHECK(x.is_contiguous(), "conv_tf32: x must be contiguous");
    TORCH_CHECK(w2.is_contiguous(), "conv_tf32: w2 must be contiguous");
    TORCH_CHECK(x.dim() == 4, "conv_tf32: x must be 4D [N,C,H,W]");
    TORCH_CHECK(w2.dim() == 2, "conv_tf32: w2 must be 2D [K,Cout]");

    int64_t N = x.size(0);
    int64_t C = x.size(1);
    int64_t H = x.size(2);
    int64_t W = x.size(3);
    int64_t K = C * ks * ks;

    TORCH_CHECK(w2.size(1) == CONV_COUT_HOST, "conv_tf32: Cout must be 64");
    TORCH_CHECK(w2.size(0) == K, "conv_tf32: w2 rows must equal Cin*KS*KS");
    TORCH_CHECK(K % 8 == 0, "conv_tf32: K must be a multiple of 8");
    TORCH_CHECK(K <= 144, "conv_tf32: K must be <= 144");
    TORCH_CHECK(H >= ks && W >= ks, "conv_tf32: input smaller than kernel");

    int64_t OH = H - ks + 1;
    int64_t OW = W - ks + 1;
    auto y = torch::empty({N, CONV_COUT_HOST, OH, OW}, x.options());

    int64_t total = N * OH * OW;
    if (total == 0) return y;

    const int block = 256;
    const int grid = (int)((total + CONV_BM_HOST - 1) / CONV_BM_HOST);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_tf32_wmma_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        w2.data_ptr<float>(),
        y.data_ptr<float>(),
        (int)C, (int)H, (int)W, ks, (int)OH, (int)OW, (int)K, (int)total);

    return y;
}
"""

conv_tf32_cpp_source = (
    "torch::Tensor conv_tf32_cuda(torch::Tensor x, torch::Tensor w2, int ks);"
)

# Host-side constants used by the wrapper (must match the device defines).
conv_tf32_source = conv_tf32_source.replace(
    "torch::Tensor conv_tf32_cuda(torch::Tensor x, torch::Tensor w2, int ks) {",
    "static const int CONV_COUT_HOST = 64;\n"
    "static const int CONV_BM_HOST = 128;\n\n"
    "torch::Tensor conv_tf32_cuda(torch::Tensor x, torch::Tensor w2, int ks) {",
)

conv_tf32_ops = load_inline(
    name="conv_tf32_wmma",
    cpp_sources=conv_tf32_cpp_source,
    cuda_sources=conv_tf32_source,
    functions=["conv_tf32_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)

# ---------------------------------------------------------------------------
# Fused channel-wise min of (conv_output[c] + bias[c]) followed by tanh(tanh(.)).
# Unchanged from the previous phase.
# ---------------------------------------------------------------------------
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void min_bias_tanh2_kernel(const float* __restrict__ y,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int C, int HW, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;
    const float* base = y + (size_t)n * C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        m = fminf(m, base[(size_t)c * HW] + bias[c]);
    }
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.is_contiguous(), "fused_min_bias_tanh2: y must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;
    int64_t total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    const int block = 256;
    const int grid = (int)((total + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_kernel<<<grid, block, 0, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)HW, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (TF32 tensor-core WMMA implicit GEMM, custom kernel), followed by
    a fused channel-wise min with bias add and double tanh (custom kernel).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_op = conv_tf32_ops
        self.fused = fused_ops

    def forward(self, x):
        # Weight as [K, Cout] with K = Cin*KS*KS, matching the im2col ordering.
        w2 = self.conv.weight.reshape(self.out_channels, -1).t().contiguous()
        y = self.conv_op.conv_tf32_cuda(x.contiguous(), w2, self.kernel_size)
        bias = self.conv.bias.contiguous()
        return self.fused.fused_min_bias_tanh2_cuda(y, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
