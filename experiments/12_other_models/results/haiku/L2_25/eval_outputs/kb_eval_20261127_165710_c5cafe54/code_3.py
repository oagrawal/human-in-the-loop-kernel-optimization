import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh, computed as an implicit GEMM on TF32 tensor cores (WMMA m16n16k8).
#
# Block = 4 warps (128 threads) computes a 4x32 output tile for one image.
#   - Warp w owns output row w of the tile: 32 pixels = two 16-pixel M-fragments.
#   - Input halo (16 ch x 6 rows x 34 cols) is staged once in shared memory (TF32-rounded).
#   - Weights [64][144] (K = c*9 + ky*3 + kx, which is exactly the flat weight layout)
#     are staged once in shared memory (TF32-rounded), used as col-major B fragments.
#   - Main loop over K = 144 in steps of 8: each lane gathers one pixel's 8 im2col
#     values into a per-warp A buffer (col-major, conflict-free), then each warp issues
#     2 A-loads, 4 B-loads and 8 mma_sync (2 M x 4 N accumulator fragments).
#   - Epilogue reuses the weight region as a staging buffer for the accumulators, adds
#     the bias, takes the channel-min with a float4 reduction across 2 half-warps,
#     applies tanh(tanh(.)) and writes the output.

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <ATen/cuda/CUDAContext.h>

#define CIN      16
#define KOUT     64
#define KS       3
#define KDIM     144          // CIN * KS * KS
#define NWARPS   4
#define NTHREADS (32 * NWARPS)
#define TILE_H   NWARPS       // one output row per warp
#define TILE_W   32           // two 16-pixel M fragments per warp
#define IN_H     (TILE_H + KS - 1)   // 6
#define IN_W     (TILE_W + KS - 1)   // 34
#define CPAD     68           // padded row stride for C staging (floats, multiple of 4)
#define SMEM_FLOATS (KOUT * KDIM + CIN * IN_H * IN_W + NWARPS * 8 * 32)

__global__ void __launch_bounds__(NTHREADS, 3)
fused_conv_min_tanh_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int H, int W)
{
    extern __shared__ __align__(128) float smem[];
    float* Bs   = smem;                          // [64][144] TF32 weights, Bs[n*144 + k]
    float* s_in = Bs + KOUT * KDIM;              // [16][6][34] TF32 input halo
    float* As   = s_in + CIN * IN_H * IN_W;      // [4 warps][8 k][32 pixels], col-major A

    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    const int n    = blockIdx.z;
    const int oy0  = blockIdx.y * TILE_H;
    const int ox0  = blockIdx.x * TILE_W;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Stage weights (flat [64][16][3][3] == Bs[n*144 + k]) as TF32 ----
    for (int i = tid; i < KOUT * KDIM; i += NTHREADS) {
        Bs[i] = nvcuda::wmma::__float_to_tf32(w[i]);
    }

    // ---- Stage 16-channel 6x34 input halo as TF32, zero-filled out of range ----
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int i = tid; i < CIN * IN_H * IN_W; i += NTHREADS) {
        const int c  = i / (IN_H * IN_W);
        const int r  = i - c * IN_H * IN_W;
        const int iy = r / IN_W;
        const int ix = r - iy * IN_W;
        const int gy = oy0 + iy;
        const int gx = ox0 + ix;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_in[i] = nvcuda::wmma::__float_to_tf32(v);
    }
    __syncthreads();

    // ---- Accumulators: 2 M-fragments x 4 N-fragments per warp ----
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> acc[2][4];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh)
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc)
            nvcuda::wmma::fill_fragment(acc[mh][nc], 0.0f);

    float* Aw = As + warp * (8 * 32);

    // ---- Main loop over K = 144 in steps of 8 ----
    for (int ks = 0; ks < KDIM / 8; ++ks) {
        // Gather A tile: As[k][m] with m = lane (output column), k = 8 im2col entries
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int kk = ks * 8 + k;
            const int c  = kk / 9;
            const int r  = kk - c * 9;
            const int ky = r / 3;
            const int kx = r - ky * 3;
            Aw[k * 32 + lane] = s_in[(c * IN_H + warp + ky) * IN_W + lane + kx];
        }
        __syncwarp();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
                               nvcuda::wmma::precision::tf32,
                               nvcuda::wmma::col_major> a_frag[2];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
                               nvcuda::wmma::precision::tf32,
                               nvcuda::wmma::col_major> b_frag[4];

        #pragma unroll
        for (int mh = 0; mh < 2; ++mh)
            nvcuda::wmma::load_matrix_sync(a_frag[mh], Aw + mh * 16, 32);
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc)
            nvcuda::wmma::load_matrix_sync(b_frag[nc], Bs + nc * 16 * KDIM + ks * 8, KDIM);

        #pragma unroll
        for (int mh = 0; mh < 2; ++mh)
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc)
                nvcuda::wmma::mma_sync(acc[mh][nc], a_frag[mh], b_frag[nc], acc[mh][nc]);

        __syncwarp();
    }

    // ---- Epilogue: all warps must be done reading smem before reuse ----
    __syncthreads();

    // Weight region is free now: per-warp C staging of 16 x 68 floats
    float* Cw = Bs + warp * (16 * CPAD);
    const int p = lane & 15;     // pixel within M-fragment
    const int h = lane >> 4;     // channel half (0: ch 0..31, 1: ch 32..63)
    const float INF = __int_as_float(0x7f800000);

    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc)
            nvcuda::wmma::store_matrix_sync(Cw + nc * 16, acc[mh][nc], CPAD,
                                            nvcuda::wmma::mem_row_major);
        __syncwarp();

        float mn = INF;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float4 v  = *reinterpret_cast<const float4*>(Cw + p * CPAD + h * 32 + 4 * t);
            const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + h * 32 + 4 * t));
            mn = fminf(mn, fminf(fminf(v.x + b4.x, v.y + b4.y),
                                 fminf(v.z + b4.z, v.w + b4.w)));
        }
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));

        const int oy = oy0 + warp;
        const int ox = ox0 + mh * 16 + p;
        if (h == 0 && oy < OH && ox < OW) {
            out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(mn));
        }
        __syncwarp();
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
    dim3 grid((OW + TILE_W - 1) / TILE_W, (OH + TILE_H - 1) / TILE_H, N);
    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);

    cudaFuncSetAttribute(fused_conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_kernel<<<grid, block, smem_bytes, stream>>>(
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
    name="fused_conv_min_tanh_tf32_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh.
    The convolution is an implicit GEMM on TF32 tensor cores (WMMA), fused with
    the bias, channel-min and double-tanh epilogue in a single CUDA kernel.
    The conv parameters stay in nn.Conv2d so the state dict and init are unchanged.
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
