import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid convolution (16 -> 64 channels, TF32 tensor cores via WMMA)
# followed by bias add, channel-wise min, and two tanh activations.
#   out[n,0,oh,ow] = tanh(tanh( min_c( conv(x)[n,c,oh,ow] + bias[c] ) ))
#
# The 64-channel conv output never leaves the chip. Each block computes an
# 8x32 output tile for all 64 channels (256 pixels) with an implicit GEMM:
#   M = pixels (16 per WMMA tile), N = 64 channels (4 WMMA tiles), K = 9 taps x 16 channels.
# Each warp owns one output row (8 rows / 8 warps) x 32 columns (2 M-tiles) x 64 channels.

fused_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN 16
#define COUT 64
#define KS 3
#define TILE_H 8
#define TILE_W 32
#define HALO_H (TILE_H + KS - 1)          // 10
#define HALO_W (TILE_W + KS - 1)          // 34
#define NTHREADS 256
#define SCR_LD 68                          // epilogue scratch row stride (floats), multiple of 4
#define SMEM_IN_FLOATS (HALO_H * HALO_W * CIN)     // 5440
#define SMEM_W_FLOATS  (KS * KS * CIN * COUT)      // 9216
#define SMEM_BYTES ((SMEM_IN_FLOATS + SMEM_W_FLOATS + COUT) * 4)  // 58880

__global__ void __launch_bounds__(NTHREADS, 2)
conv3x3_min_tanh2_kernel(const float* __restrict__ x,
                         const float* __restrict__ wp,     // packed [tap=9][c=16][oc=64]
                         const float* __restrict__ bias,   // [64]
                         float* __restrict__ out,          // [N,1,OH,OW]
                         int H, int W, int OH, int OW)
{
    extern __shared__ __align__(128) unsigned char smem_raw[];
    float* s_in   = reinterpret_cast<float*>(smem_raw);
    float* s_w    = s_in + SMEM_IN_FLOATS;
    float* s_bias = s_w + SMEM_W_FLOATS;

    const int tid  = threadIdx.x;
    const int n    = blockIdx.z;
    const int oh0  = blockIdx.y * TILE_H;
    const int ow0  = blockIdx.x * TILE_W;
    const int h0   = oh0;   // valid conv: input halo origin == output tile origin
    const int w0   = ow0;

    // ---- Stage input halo (TF32-rounded) in [row][col][c] layout ----
    const float* xn = x + (size_t)n * CIN * H * W;
    #pragma unroll 4
    for (int idx = tid; idx < SMEM_IN_FLOATS; idx += NTHREADS) {
        const int col = idx % HALO_W;
        const int t   = idx / HALO_W;
        const int r   = t % HALO_H;
        const int c   = t / HALO_H;
        const int gh  = h0 + r;
        const int gw  = w0 + col;
        float v = 0.f;
        if (gh < H && gw < W) v = xn[((size_t)c * H + gh) * W + gw];
        s_in[(r * HALO_W + col) * CIN + c] = wmma::__float_to_tf32(v);
    }

    // ---- Stage packed weights (TF32-rounded) and bias ----
    for (int i = tid; i < SMEM_W_FLOATS; i += NTHREADS)
        s_w[i] = wmma::__float_to_tf32(wp[i]);
    if (tid < COUT) s_bias[tid] = bias[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Implicit GEMM mainloop: 9 taps x 2 k-steps of 8 channels ----
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    #pragma unroll
    for (int kh = 0; kh < KS; kh++) {
        #pragma unroll
        for (int kw = 0; kw < KS; kw++) {
            const int t = kh * KS + kw;
            #pragma unroll
            for (int ks = 0; ks < CIN / 8; ks++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b[4];
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    wmma::load_matrix_sync(b[j], s_w + (t * CIN + ks * 8) * COUT + j * 16, COUT);

                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
                    const float* ap = s_in + ((warp + kh) * HALO_W + i * 16 + kw) * CIN + ks * 8;
                    wmma::load_matrix_sync(a, ap, CIN);
                    #pragma unroll
                    for (int j = 0; j < 4; j++)
                        wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
                }
            }
        }
    }

    // ---- Epilogue: channel-wise min + bias, double tanh ----
    __syncthreads();   // s_w is reused as per-warp scratch; all warps must be done reading it
    float* scr = s_w + warp * (16 * SCR_LD);
    const int p    = lane & 15;     // pixel within the 16-pixel M-tile
    const int half = lane >> 4;     // which 32-channel half

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++)
            wmma::store_matrix_sync(scr + j * 16, acc[i][j], SCR_LD, wmma::mem_row_major);
        __syncwarp();

        const float* row = scr + p * SCR_LD + half * 32;
        float mn = INFINITY;
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 v  = *reinterpret_cast<const float4*>(row + 4 * q);
            float4 bb = *reinterpret_cast<const float4*>(s_bias + half * 32 + 4 * q);
            mn = fminf(mn, v.x + bb.x);
            mn = fminf(mn, v.y + bb.y);
            mn = fminf(mn, v.z + bb.z);
            mn = fminf(mn, v.w + bb.w);
        }
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));

        if (half == 0) {
            const int oh = oh0 + warp;
            const int ow = ow0 + i * 16 + p;
            if (oh < OH && ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(mn));
            }
        }
        __syncwarp();
    }
}

torch::Tensor conv3x3_min_tanh2_cuda(torch::Tensor x, torch::Tensor wp, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(x.size(1) == CIN, "x channel count must be 16");
    TORCH_CHECK(wp.is_cuda() && wp.scalar_type() == torch::kFloat32 && wp.is_contiguous(),
                "wp must be a contiguous float32 CUDA tensor");
    TORCH_CHECK(wp.numel() == KS * KS * CIN * COUT, "wp has wrong size");
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous(),
                "bias must be a contiguous float32 CUDA tensor");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N == 0 || OH <= 0 || OW <= 0) return out;

    dim3 grid((OW + TILE_W - 1) / TILE_W, (OH + TILE_H - 1) / TILE_H, N);
    dim3 block(NTHREADS);

    cudaFuncSetAttribute(conv3x3_min_tanh2_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv3x3_min_tanh2_kernel<<<grid, block, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        wp.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv3x3_min_tanh2_cuda(torch::Tensor x, torch::Tensor wp, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv3x3_min_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["conv3x3_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d(16->64, k=3) followed by channel-wise min, bias add, and double tanh,
    implemented as a single fused CUDA kernel. The convolution runs as an implicit
    GEMM on TF32 tensor cores (WMMA), so the 64-channel conv output is never
    written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        # Repack weights [OC, C, KH, KW] -> [KH*KW, C, OC] for the kernel.
        wp = self.conv.weight.detach().permute(2, 3, 1, 0).contiguous().reshape(9, 16, 64)
        bias = self.conv.bias.detach().contiguous()
        return self.fused.conv3x3_min_tanh2_cuda(x, wp, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
