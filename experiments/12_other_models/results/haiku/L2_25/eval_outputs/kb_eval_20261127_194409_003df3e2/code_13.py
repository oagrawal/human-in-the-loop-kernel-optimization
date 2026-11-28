import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid convolution (16 -> 64 channels) computed as a TF32 wmma
# implicit GEMM, with the channel-min, bias add, and double tanh applied in the
# epilogue. The conv output y is never written to global memory.
#
# GEMM view: M = output pixels in a 64-wide row segment, N = 64 out channels,
#            K = 16*3*3 = 144 with k = ci*9 + kh*3 + kw.
# Block: 128 threads (4 warps). Block handles 64 consecutive pixels of one output
#        row for one image. Grid = (4 column tiles, 254 rows, N images).
# Shared memory:
#   in_s[16][3][66]  : TF32-rounded input halo (NCHW, coalesced load)
#   B_s[144][64]     : TF32-rounded weights in k-major order
#   A_s[64][8]       : per-K-step A tile gathered from in_s
#   C_s[64][68]      : accumulator staging for the epilogue (aliases B_s after the loop)

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CI 16
#define COUT 64
#define HIN 256
#define WIN 256
#define HOUT 254
#define WOUT 254
#define KDIM 144          // 16 * 3 * 3
#define TILE_W 64         // output pixels per block (within one row)
#define INW 66            // halo columns = TILE_W + 2
#define CSTRIDE 68        // C_s row stride (multiple of 4 for wmma float store)

#define IN_S_SIZE (CI * 3 * INW)        // 3168 floats
#define B_S_SIZE  (KDIM * COUT)         // 9216 floats
#define A_S_SIZE  (TILE_W * 8)          // 512 floats
#define SMEM_FLOATS (IN_S_SIZE + B_S_SIZE + A_S_SIZE)   // 12896 floats (~50.4 KB)

__global__ void __launch_bounds__(128) conv_min_tanh2_wmma_kernel(
        const float* __restrict__ x,
        const float* __restrict__ w,
        const float* __restrict__ bias,
        float* __restrict__ out)
{
    extern __shared__ __align__(128) float smem[];
    float* in_s = smem;
    float* B_s  = smem + IN_S_SIZE;
    float* A_s  = B_s + B_S_SIZE;
    float* C_s  = B_s;   // aliased: B_s is free after the main loop

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int tile = blockIdx.x;
    const int oh   = blockIdx.y;
    const int n    = blockIdx.z;
    const int ow0  = tile * TILE_W;

    // ---- Load input halo: in_s[ci][kh][col] = x[n][ci][oh+kh][ow0+col] (zero outside) ----
    for (int idx = tid; idx < IN_S_SIZE; idx += 128) {
        int ci  = idx / (3 * INW);
        int r   = idx - ci * (3 * INW);
        int kh  = r / INW;
        int col = r - kh * INW;
        int iw  = ow0 + col;
        float v = 0.0f;
        if (iw < WIN) {
            v = x[(((size_t)n * CI + ci) * HIN + (oh + kh)) * WIN + iw];
        }
        in_s[idx] = wmma::__float_to_tf32(v);
    }

    // ---- Load weights: B_s[k][nn] = w[nn][k], k = ci*9 + kh*3 + kw ----
    for (int idx = tid; idx < B_S_SIZE; idx += 128) {
        int nn = idx / KDIM;
        int k  = idx - nn * KDIM;
        B_s[k * COUT + nn] = wmma::__float_to_tf32(w[idx]);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

    // ---- Main loop: 18 K-steps of 8 ----
    for (int s = 0; s < KDIM / 8; ++s) {
        // Gather A tile: A_s[m][j] = in_s[ci][kh][m + kw] for k = 8s + j
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int e   = tid + i * 128;      // 0..511
            int m   = e >> 3;
            int j   = e & 7;
            int k   = s * 8 + j;
            int ci  = k / 9;
            int rem = k - ci * 9;
            int kh  = rem / 3;
            int kw  = rem - kh * 3;
            A_s[e] = in_s[(ci * 3 + kh) * INW + m + kw];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, A_s + warp * 16 * 8, 8);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
            wmma::load_matrix_sync(b_frag, B_s + s * 8 * COUT + j * 16, COUT);
            wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
        }
        __syncthreads();   // A_s may be overwritten in the next step
    }

    // ---- Epilogue: stage accumulators in C_s (aliases B_s) ----
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(C_s + warp * 16 * CSTRIDE + j * 16, acc[j],
                                CSTRIDE, wmma::mem_row_major);
    }
    __syncthreads();

    if (tid < TILE_W) {
        int ow = ow0 + tid;
        if (ow < WOUT) {
            const float* crow = C_s + tid * CSTRIDE;
            float m = INFINITY;
            #pragma unroll 8
            for (int c = 0; c < COUT; ++c) {
                m = fminf(m, crow[c] + __ldg(bias + c));
            }
            float t = tanhf(tanhf(m));
            out[((size_t)n * HOUT + oh) * WOUT + ow] = t;
        }
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CI && x.size(2) == HIN && x.size(3) == WIN,
                "x must be [N,16,256,256]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CI &&
                w.size(2) == 3 && w.size(3) == 3, "w must be [64,16,3,3]");
    TORCH_CHECK(b.numel() == COUT, "bias must have 64 elements");

    const int64_t N = x.size(0);
    auto out = torch::empty({N, 1, HOUT, WOUT}, x.options());

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(conv_min_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    dim3 grid(4, HOUT, (unsigned int)N);
    dim3 block(128);
    auto stream = at::cuda::getCurrentCUDAStream();

    conv_min_tanh2_wmma_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>());

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_wmma_v1",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3x3 valid convolution (16 -> 64, TF32 tensor cores via a wmma implicit GEMM),
    fused with channel-wise min over (conv + bias), followed by tanh(tanh(.)).
    The convolution output is never materialized in global memory.
    nn.Conv2d is kept only as the parameter holder (weight and bias).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        w = self.conv.weight.contiguous()
        b = self.conv.bias.contiguous()
        return self.fused.fused_conv_min_tanh2_cuda(x, w, b)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
