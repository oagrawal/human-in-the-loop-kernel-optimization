import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 conv (16 -> 64 channels, TF32 tensor cores via WMMA implicit GEMM)
# + bias + channel-min + tanh(tanh(.)). The 64-channel conv output never goes to DRAM.
#
# Tiling: each block processes tiles of 64 consecutive output pixels from one output row
# (n, oh) for all 64 output channels. The block is persistent and loops over tiles.
# Weights stay resident in shared memory for the whole kernel.
#
# GEMM view per tile: M = 64 pixels, N = 64 channels, K = 16 * 3 * 3 = 144.
# The 3x3 kernel is split into 9 (kh, kw) taps, each a K=16 GEMM over input channels.
# For each tap, the A operand (pixels x channels) is a col-major view into shared memory.
# Shifted copies of the input (one per kw) keep every WMMA fragment pointer 32-byte aligned.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN 16
#define COUT 64
#define KS 3
#define TILE_PIX 64
#define CPAD 68
#define NTHREADS 128

__global__ void __launch_bounds__(NTHREADS, 2)
conv_min_bias_tanh2_kernel(const float* __restrict__ x,
                           const float* __restrict__ wgt,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int N, int H, int W, int OH, int OW,
                           int tiles_per_row, int total_tiles)
{
    extern __shared__ __align__(256) float smem[];
    float* w_s  = smem;                       // [9 taps][64 co][16 ci]  = 9216 floats
    float* s_in = smem + 9216;                // [3 kw][16 ci][3 kh][64 x] = 9216 floats
                                              // (reused as C tile [64][CPAD] in epilogue)
    float* b_s  = smem + 9216 + 9216;         // [64] bias

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    // Load weights once per block: w_s[(kk*64 + co)*16 + ci] = W[co][ci][kh][kw]
    for (int i = tid; i < 9216; i += NTHREADS) {
        int ci = i & 15;
        int co = (i >> 4) & 63;
        int kk = i >> 10;
        int kh = kk / 3;
        int kw = kk - kh * 3;
        w_s[i] = __ldg(wgt + ((co * CIN + ci) * KS + kh) * KS + kw);
    }
    if (tid < COUT) b_s[tid] = __ldg(bias + tid);
    __syncthreads();

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int r  = tile / tiles_per_row;
        const int tw = tile - r * tiles_per_row;
        const int n  = r / OH;
        const int oh = r - n * OH;
        const int ow0 = tw * TILE_PIX;

        // Stage shifted input halo: s_in[kw][ci][kh][x] = in[n][ci][oh+kh][ow0+x+kw] (0 beyond W)
        for (int i = 0; i < 72; ++i) {
            int idx = tid + i * NTHREADS;
            int xx  = idx & 63;
            int t1  = idx >> 6;          // 0..143
            int kh  = t1 % 3;
            int t2  = t1 / 3;            // 0..47
            int ci  = t2 & 15;
            int kw  = t2 >> 4;
            int col = ow0 + xx + kw;
            float v = 0.f;
            if (col < W) {
                size_t off = ((size_t)(n * CIN + ci) * H + (oh + kh)) * W + col;
                v = __ldg(x + off);
            }
            s_in[((kw * CIN + ci) * 3 + kh) * 64 + xx] = v;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) wmma::fill_fragment(acc[g], 0.0f);

        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a;
                    // A(pixel p, ci) = s_in[(kw*16 + h*8 + c)*192 + kh*64 + warp*16 + p]
                    wmma::load_matrix_sync(a, s_in + (kw * CIN + h * 8) * 192 + kh * 64 + warp * 16, 192);
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b;
                        // B(ci, co) = w_s[((kh*3+kw)*64 + g*16 + c)*16 + h*8 + r]
                        wmma::load_matrix_sync(b, w_s + ((kh * 3 + kw) * 64 + g * 16) * 16 + h * 8, 16);
                        wmma::mma_sync(acc[g], a, b, acc[g]);
                    }
                }
            }
        }

        // Accumulators -> C tile in shared memory (aliases s_in; all warps finished reading it)
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            wmma::store_matrix_sync(s_in + warp * 16 * CPAD + g * 16, acc[g], CPAD, wmma::mem_row_major);
        }
        __syncthreads();

        // Epilogue: two threads per pixel, each handles half the channels (interleaved by parity)
        const int p  = tid >> 1;
        const int hh = tid & 1;
        const float* crow = s_in + p * CPAD;
        float m = INFINITY;
        #pragma unroll 8
        for (int j = 0; j < 32; ++j) {
            int c = 2 * j + hh;
            m = fminf(m, crow[c] + b_s[c]);
        }
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));

        const int ow = ow0 + p;
        if (hh == 0 && ow < OW) {
            out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
        }
        __syncthreads();
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.size(1) == CIN, "kernel expects 16 input channels");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == COUT && weight.size(1) == CIN &&
                weight.size(2) == KS && weight.size(3) == KS,
                "kernel expects weight [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int64_t N = x.size(0);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t OH = H - (KS - 1);
    const int64_t OW = W - (KS - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 conv");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int64_t tiles_per_row = (OW + TILE_PIX - 1) / TILE_PIX;
    const int64_t total_tiles = N * OH * tiles_per_row;
    if (total_tiles == 0) return out;

    const size_t smem_bytes = (size_t)(9216 * 2 + COUT) * sizeof(float);
    cudaFuncSetAttribute((const void*)conv_min_bias_tanh2_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    int device = 0;
    cudaGetDevice(&device);
    int num_sms = 108;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);

    int grid = (int)std::min<int64_t>(total_tiles, (int64_t)num_sms * 2);
    auto stream = at::cuda::getCurrentCUDAStream();

    conv_min_bias_tanh2_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)N, (int)H, (int)W, (int)OH, (int)OW,
        (int)tiles_per_row, (int)total_tiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_wmma_v2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d(16 -> 64, 3x3) followed by channel-wise min (with bias) and tanh(tanh(.)),
    all computed in one custom CUDA kernel. The conv is implemented as an implicit GEMM
    on TF32 tensor cores (WMMA). The 64-channel intermediate is never written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.fused_conv_min_tanh2_cuda(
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
