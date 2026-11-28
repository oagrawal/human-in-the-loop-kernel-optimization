import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh, with the convolution implemented as an implicit GEMM on TF32
# Tensor Cores (WMMA m16n16k8, FP32 accumulate).
#
# GEMM view: C[pixels x 64] = A[pixels x 144] * B[144 x 64], k = c*9 + ky*3 + kx.
#  - A (im2col patch) is gathered on the fly from a shared-memory halo, never
#    written to global memory.
#  - B is the host-permuted weight matrix [144][64] (row-major), read straight
#    from global memory into WMMA fragments (L1/L2 resident).
#
# Block: 256 threads = 8 warps, 16x16 output tile, all 64 output channels.
# Warp w owns output rows 2w and 2w+1 (two M-tiles of 16 pixels each), so each
# warp keeps 2 x 4 = 8 accumulator fragments. The epilogue streams accumulators
# through a small per-warp scratch tile and reduces the channel-wise min in
# registers, then applies tanh(tanh(.)).

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <ATen/cuda/CUDAContext.h>

namespace wmma = nvcuda::wmma;

#define CIN       16
#define KOUT      64
#define KS        3
#define KTOT      144          // CIN * KS * KS
#define TILE      16
#define IT        18           // TILE + KS - 1
#define NTHREADS  256
#define NWARPS    8

__global__ void __launch_bounds__(NTHREADS, 2)
fused_conv_min_tanh_wmma_kernel(const float* __restrict__ x,
                                const float* __restrict__ wperm,   // [144][64]
                                const float* __restrict__ bias,    // [64]
                                float* __restrict__ out,
                                int H, int W)
{
    extern __shared__ __align__(128) float smem[];
    float* s_in = smem;                          // [16][18][18]  (TF32-rounded)
    float* As   = smem + CIN * IT * IT;          // [8 warps][2 mtiles][16 px][8 k]
    float* Cs   = As + NWARPS * 2 * 128;         // [8 warps][16 px][16 ch]

    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    const int n   = blockIdx.z;
    const int oy0 = blockIdx.y * TILE;
    const int ox0 = blockIdx.x * TILE;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Stage the 16 x 18 x 18 input halo (TF32-rounded, zero-filled) ----
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int i = tid; i < CIN * IT * IT; i += NTHREADS) {
        const int c  = i / (IT * IT);
        const int r  = i - c * IT * IT;
        const int iy = r / IT;
        const int ix = r - iy * IT;
        const int gy = oy0 + iy;
        const int gx = ox0 + ix;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_in[i] = wmma::__float_to_tf32(v);
    }
    __syncthreads();

    // ---- Per-warp implicit GEMM ----
    const int p  = lane >> 1;          // pixel within a 16-pixel row (A row)
    const int j0 = (lane & 1) * 4;     // first of 4 k-values this lane gathers
    float* As_w = As + warp * 256;     // 2 x [16][8]
    float* Cs_w = Cs + warp * 256;     // [16][16]

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            wmma::fill_fragment(acc[m][q], 0.0f);

    for (int kk = 0; kk < KTOT / 8; ++kk) {
        // Halo offsets (excluding the row base) for this lane's 4 k-values
        int soff[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int k   = kk * 8 + j0 + t;
            const int c   = k / 9;
            const int rem = k - c * 9;
            const int ky  = rem / 3;
            const int kx  = rem - ky * 3;
            soff[t] = c * IT * IT + ky * IT + kx;
        }

        // Gather A tiles for both M-tiles (row lr = 2*warp + m)
        __syncwarp();
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int base = (2 * warp + m) * IT + p;
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                As_w[m * 128 + p * 8 + j0 + t] = s_in[soff[t] + base];
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> a_frag[2];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            wmma::load_matrix_sync(a_frag[m], As_w + m * 128, 8);

        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> b_frag[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wmma::load_matrix_sync(b_frag[q], wperm + kk * 8 * KOUT + q * 16, KOUT);
            #pragma unroll
            for (int e = 0; e < b_frag[q].num_elements; ++e)
                b_frag[q].x[e] = wmma::__float_to_tf32(b_frag[q].x[e]);
        }

        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                wmma::mma_sync(acc[m][q], a_frag[m], b_frag[q], acc[m][q]);
    }

    // ---- Fused epilogue: bias, channel-wise min, double tanh ----
    const float INF = __int_as_float(0x7f800000);
    const int h = lane & 1;            // which 8-channel half of each 16-ch tile

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        float mn = INF;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wmma::store_matrix_sync(Cs_w, acc[m][q], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ch = q * 16 + h * 8 + j;
                const float v = Cs_w[p * 16 + h * 8 + j] + __ldg(bias + ch);
                mn = fminf(mn, v);
            }
            __syncwarp();
        }
        // combine the two lanes that cover the same pixel
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));

        if (h == 0) {
            const int lr = 2 * warp + m;
            const int gy = oy0 + lr;
            const int gx = ox0 + p;
            if (gy < OH && gx < OW) {
                out[((size_t)n * OH + gy) * OW + gx] = tanhf(tanhf(mn));
            }
        }
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x,
                                       torch::Tensor wperm,
                                       torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wperm.is_cuda(), "wperm must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wperm.scalar_type() == torch::kFloat32, "wperm must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    x = x.contiguous();
    wperm = wperm.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(wperm.dim() == 2 && wperm.size(0) == KTOT && wperm.size(1) == KOUT,
                "wperm must be [144, 64]");
    TORCH_CHECK(bias.numel() == KOUT, "bias must have 64 elements");

    const int N  = x.size(0);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 block(NTHREADS);
    dim3 grid((OW + TILE - 1) / TILE, (OH + TILE - 1) / TILE, N);
    const size_t smem_bytes =
        (size_t)(CIN * IT * IT + NWARPS * 2 * 128 + NWARPS * 256) * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_wmma_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        wperm.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor wperm, torch::Tensor bias);"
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
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh, fused into one custom
    CUDA kernel that runs the convolution as an implicit GEMM on TF32 Tensor Cores.
    The conv parameters stay in nn.Conv2d so the state dict and init are unchanged.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # [Cout, Cin, 3, 3] -> [Cin*9, Cout] row-major for the GEMM B operand
        w = self.conv.weight.reshape(self.conv.out_channels, -1).t().contiguous()
        return fused_ext.fused_conv_min_tanh_cuda(x, w, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
