import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh.
#
# The convolution is an implicit GEMM run on TF32 tensor cores (wmma m16n16k8):
#   M = output pixels (16 per tile column group), N = 64 output channels (4 tiles of 16),
#   K = 9 taps x 16 input channels, consumed in chunks of 8 channels.
# Each block computes a 16x8 output tile for one image, with 8 warps (warp w owns output
# row oy0 + w). The 16x10x18 input halo and the 9x64x16 TF32 weight matrix are staged in
# shared memory. The 64-channel intermediate stays in tensor-core accumulators and is
# reduced (bias, min over channels, double tanh) in the epilogue, so it never reaches
# global memory.

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <mma.h>

using namespace nvcuda;

#define CIN       16
#define KOUT      64
#define KS        3
#define TH        8                 // output rows per block (= number of warps)
#define TW        16                // output cols per block
#define IH        (TH + KS - 1)     // 10
#define IW        (TW + KS - 1)     // 18
#define NTHREADS  256
#define NWARPS    (NTHREADS / 32)

#define S_IN_FLOATS  (CIN * IH * IW)          // 2880
#define W_FLOATS     (KS * KS * KOUT * CIN)   // 9216
#define A_FLOATS     (16 * 8)                 // per-warp A tile
#define C_FLOATS     (16 * 16)                // per-warp accumulator scratch
#define SMEM_FLOATS  (S_IN_FLOATS + W_FLOATS + NWARPS * A_FLOATS + NWARPS * C_FLOATS)

__global__ void __launch_bounds__(NTHREADS)
fused_conv_min_tanh_wmma_kernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int H, int W)
{
    extern __shared__ __align__(128) float smem[];
    float* s_in      = smem;                       // [CIN][IH][IW], TF32-rounded
    float* wS        = s_in + S_IN_FLOATS;         // [tap][kout][c], TF32-rounded
    float* abuf_all  = wS + W_FLOATS;              // [warp][16][8]
    float* cbuf_all  = abuf_all + NWARPS * A_FLOATS; // [warp][16][16]

    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    const int n   = blockIdx.z;
    const int oy0 = blockIdx.y * TH;
    const int ox0 = blockIdx.x * TW;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Stage the 16-channel 10x18 input halo (NCHW, coalesced) ----
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int i = tid; i < S_IN_FLOATS; i += NTHREADS) {
        const int c   = i / (IH * IW);
        const int r   = i - c * (IH * IW);
        const int iy  = r / IW;
        const int ix  = r - iy * IW;
        const int gy  = oy0 + iy;
        const int gx  = ox0 + ix;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_in[i] = wmma::__float_to_tf32(v);
    }

    // ---- Stage weights as B: wS[tap][kout][c] ----
    for (int i = tid; i < W_FLOATS; i += NTHREADS) {
        const int c    = i & 15;
        const int kout = (i >> 4) & 63;
        const int tap  = i >> 10;
        wS[i] = wmma::__float_to_tf32(w[(kout * CIN + c) * (KS * KS) + tap]);
    }
    __syncthreads();

    // ---- Main implicit-GEMM loop on tensor cores ----
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

    float* abuf = abuf_all + warp * A_FLOATS;

    #pragma unroll
    for (int ky = 0; ky < KS; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < KS; ++kx) {
            const int tap = ky * KS + kx;
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int cchunk = cc * 8;

                // Gather A tile: 16 pixels x 8 channels, row-major, ldm 8
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = lane + 32 * i;
                    const int p   = idx >> 3;
                    const int k   = idx & 7;
                    abuf[idx] = s_in[(cchunk + k) * (IH * IW) + (warp + ky) * IW + p + kx];
                }
                __syncwarp();

                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, abuf, 8);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b_frag;
                    wmma::load_matrix_sync(b_frag, wS + tap * 1024 + j * 256 + cchunk, 16);
                    wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
                }
                __syncwarp();
            }
        }
    }

    // ---- Epilogue: bias, min over the 64 output channels, double tanh ----
    float* cbuf = cbuf_all + warp * C_FLOATS;
    const int p = lane & 15;     // pixel within tile
    const int h = lane >> 4;     // channel half within each 16-channel tile
    const float INF = __int_as_float(0x7f800000);
    float mn = INF;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // col-major store: element (pixel m, kout n) at cbuf[m + n*16]
        wmma::store_matrix_sync(cbuf, acc[j], 16, wmma::mem_col_major);
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int ch = h * 8 + q;
            const float v = cbuf[p + ch * 16] + __ldg(bias + j * 16 + ch);
            mn = fminf(mn, v);
        }
        __syncwarp();
    }

    // Combine the two channel halves for each pixel
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));

    const int oy = oy0 + warp;
    const int ox = ox0 + p;
    if (h == 0 && oy < OH && ox < OW) {
        out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(mn));
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x,
                                       torch::Tensor weight,
                                       torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(weight.size(0) == KOUT && weight.size(1) == CIN &&
                weight.size(2) == KS && weight.size(3) == KS,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.size(0) == KOUT, "bias must be [64]");

    const int N  = x.size(0);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 block(NTHREADS);
    dim3 grid((OW + TW - 1) / TW, (OH + TH - 1) / TH, N);
    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);

    cudaFuncSetAttribute(fused_conv_min_tanh_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_wmma_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor weight, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_conv_min_tanh_wmma_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh,
    fused into a single custom CUDA kernel that runs the convolution as a
    TF32 tensor-core implicit GEMM. The conv parameters stay in nn.Conv2d so
    the state dict and initialization are unchanged.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ext.fused_conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
