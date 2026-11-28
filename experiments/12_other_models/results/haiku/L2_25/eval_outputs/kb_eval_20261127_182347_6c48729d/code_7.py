import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Keep the same cuDNN settings as the original program.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused implicit-GEMM kernel:
#   conv2d (3x3, no padding, 16 -> 64 channels, TF32 tensor cores via WMMA)
#   + bias + channel-min + tanh(tanh(.))
# The 64-channel conv output for each pixel never leaves registers/shared memory.
#
# Tile: 64 consecutive output pixels in one output row (one CTA tile).
# GEMM view per tile: C[64 ch][64 px] = W[64 ch][144 k] * X[144 k][64 px].
#   k = kw*48 + ci*3 + kh, so the input for each kw is a shifted copy of the
#   row segment, stored as Bcp[kw][j = ci*3+kh][p] (row-major, ldm = 64).
# Each of the 4 warps owns 16 pixels and four 16x16 accumulator fragments
# (all 64 channels). The epilogue stages the accumulators in shared memory
# and computes min over channels per pixel.
# The kernel is persistent: weights are staged into shared memory once per CTA.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

#define NB_C 16
#define NB_K 64
#define KTOT 144          // 16 * 3 * 3
#define TILE_P 64         // output pixels per tile (within one output row)
#define NTHREADS 128      // 4 warps, 16 pixels each
#define CS_LD 64

__global__ void __launch_bounds__(NTHREADS)
conv_min_tanh2_wmma_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int N, int H, int W, int OH, int OW,
                           int tiles_per_row, int total_tiles)
{
    extern __shared__ unsigned char smem_raw[];
    uintptr_t base = ((uintptr_t)smem_raw + 127) & ~(uintptr_t)127;
    float* Wsm    = reinterpret_cast<float*>(base);     // [64][144]  tf32-rounded
    float* Bcp    = Wsm + NB_K * KTOT;                   // [3][48][64] tf32-rounded
    float* bias_s = Bcp + 3 * 48 * TILE_P;               // [64]
    float* Cs     = Bcp;                                 // [64][64] epilogue scratch (aliases Bcp)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    // Stage weights once per CTA: Wsm[ch][kw*48 + ci*3 + kh] = w[ch][ci][kh][kw]
    for (int idx = tid; idx < NB_K * KTOT; idx += NTHREADS) {
        int ch  = idx / KTOT;
        int r   = idx - ch * KTOT;
        int ci  = r / 9;
        int r2  = r - ci * 9;
        int kh  = r2 / 3;
        int kw  = r2 - kh * 3;
        int k   = kw * 48 + ci * 3 + kh;
        Wsm[ch * KTOT + k] = wmma::__float_to_tf32(w[idx]);
    }
    for (int i = tid; i < NB_K; i += NTHREADS) bias_s[i] = bias[i];
    __syncthreads();

    for (int t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int tc    = t % tiles_per_row;
        const int rowi  = t / tiles_per_row;      // n * OH + oh
        const int oh    = rowi % OH;
        const int n     = rowi / OH;
        const int ow0   = tc * TILE_P;

        // Build the three kw-shifted input copies for this tile.
        // Bcp[kw][j][p] = x[n, ci, oh + kh, ow0 + p + kw],  j = ci*3 + kh
        for (int idx = tid; idx < 3 * 48 * TILE_P; idx += NTHREADS) {
            int kw  = idx / (48 * TILE_P);
            int rem = idx - kw * (48 * TILE_P);
            int j   = rem / TILE_P;
            int p   = rem - j * TILE_P;
            int ci  = j / 3;
            int kh  = j - ci * 3;
            int iw  = ow0 + p + kw;
            float v = 0.0f;
            if (iw < W) {
                v = x[(((size_t)n * NB_C + ci) * H + (oh + kh)) * W + iw];
            }
            Bcp[idx] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        // Tensor-core GEMM: 3 (kw) x 6 (K-slabs of 8) = 18 K-steps.
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) wmma::fill_fragment(acc[m], 0.0f);

        #pragma unroll 1
        for (int kw = 0; kw < 3; ++kw) {
            #pragma unroll 1
            for (int j0 = 0; j0 < 48; j0 += 8) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
                wmma::load_matrix_sync(bf, Bcp + kw * 48 * TILE_P + j0 * TILE_P + warp * 16, TILE_P);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
                    wmma::load_matrix_sync(af, Wsm + m * 16 * KTOT + kw * 48 + j0, KTOT);
                    wmma::mma_sync(acc[m], af, bf, acc[m]);
                }
            }
        }

        // All warps are done reading Bcp, which aliases Cs.
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            wmma::store_matrix_sync(Cs + m * 16 * CS_LD + warp * 16, acc[m], CS_LD, wmma::mem_row_major);
        }
        __syncthreads();

        // Fused epilogue: min over channels of (conv + bias), then tanh(tanh(.)).
        if (tid < TILE_P) {
            const int p = tid;
            float mn = INFINITY;
            #pragma unroll 8
            for (int ch = 0; ch < NB_K; ++ch) {
                mn = fminf(mn, Cs[ch * CS_LD + p] + bias_s[ch]);
            }
            float v = tanhf(tanhf(mn));
            int ow = ow0 + p;
            if (ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = v;
            }
        }
        // Epilogue reads of Cs must finish before the next tile overwrites Bcp.
        __syncthreads();
    }
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(w.is_cuda(), "w must be CUDA");
    TORCH_CHECK(bias.is_cuda(), "bias must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == 16, "x must be [N,16,H,W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == 64 && w.size(1) == 16 && w.size(2) == 3 && w.size(3) == 3,
                "w must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == 64, "bias must have 64 elements");

    int64_t N  = x.size(0);
    int64_t H  = x.size(2);
    int64_t W  = x.size(3);
    int64_t OH = H - 2;
    int64_t OW = W - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    int64_t tiles_per_row = (OW + TILE_P - 1) / TILE_P;
    int64_t total = N * OH * tiles_per_row;
    if (total == 0) return out;

    int dev = 0;
    cudaGetDevice(&dev);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

    size_t smem_bytes = (size_t)(NB_K * KTOT + 3 * 48 * TILE_P + NB_K) * sizeof(float) + 128;
    cudaFuncSetAttribute((const void*)conv_min_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    int64_t grid64 = std::min<int64_t>(total, (int64_t)sms * 2);
    int grid = (int)grid64;

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_tanh2_wmma_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)N, (int)H, (int)W, (int)OH, (int)OW,
        (int)tiles_per_row, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3x3 convolution (16 -> 64 channels, no padding) fused with the channel-wise
    min over the conv output, bias add, and double tanh. The conv output is never
    materialized in global memory.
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
