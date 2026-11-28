import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

conv_min_tanh_cpp = r"""
#include <torch/extension.h>
torch::Tensor conv_min_tanh_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

conv_min_tanh_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

namespace wmma = nvcuda::wmma;

// ---------------------------------------------------------------------------
// Problem constants (Conv2d 16 -> 64, kernel 3x3, valid padding, then
// channel-min with bias, tanh, tanh).
// ---------------------------------------------------------------------------
constexpr int CIN = 16;
constexpr int COUT = 64;
constexpr int KS = 3;
constexpr int KDIM = CIN * KS * KS;      // 144 (implicit GEMM K)
constexpr int KSTEPS = KDIM / 8;         // 18 k-steps of 8
constexpr int NTHREADS = 256;            // 8 warps
constexpr int NWARPS = 8;
constexpr int TILE_H = 4;                // output rows per block
constexpr int TILE_W = 32;               // output cols per block
constexpr int HALO_H = TILE_H + KS - 1;  // 6
constexpr int HALO_W = TILE_W + KS - 1;  // 34
constexpr int HALO_CP = CIN + 1;         // 17 (padded channel stride, conflict-free)
constexpr int B_LD = COUT + 4;           // 68 (padded row stride of B tile)
constexpr int STG_LD = 36;               // staging row stride (padded)
constexpr int STG_WARP = 16 * STG_LD;    // 576 floats per warp

// Shared memory layout (in floats). Aligned sections first.
constexpr int OFF_B    = 0;                              // B[144][68]  tf32
constexpr int OFF_STG  = OFF_B + KDIM * B_LD;            // per-warp staging (also A tiles)
constexpr int OFF_BIAS = OFF_STG + NWARPS * STG_WARP;    // bias[64]
constexpr int OFF_HALO = OFF_BIAS + COUT;                // halo[6][34][17] tf32
constexpr int HALO_SIZE = HALO_H * HALO_W * HALO_CP;
constexpr int SMEM_FLOATS = OFF_HALO + HALO_SIZE;
constexpr size_t SMEM_BYTES = (size_t)SMEM_FLOATS * sizeof(float);

__global__ void __launch_bounds__(NTHREADS, 2)
conv_min_tanh_kernel(const float* __restrict__ x,
                     const float* __restrict__ w,
                     const float* __restrict__ bias,
                     float* __restrict__ out,
                     int H, int W, int Hout, int Wout) {
    extern __shared__ __align__(128) float smem[];
    float* s_B    = smem + OFF_B;
    float* s_stg  = smem + OFF_STG;
    float* s_bias = smem + OFF_BIAS;
    float* s_halo = smem + OFF_HALO;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n    = blockIdx.z;
    const int oh0  = blockIdx.y * TILE_H;
    const int ow0  = blockIdx.x * TILE_W;

    // ---- Stage weights: B[k][co] = w[co*144 + k], rounded to TF32 ----------
    for (int idx = tid; idx < COUT * KDIM; idx += NTHREADS) {
        int co = idx / KDIM;
        int k  = idx - co * KDIM;
        s_B[k * B_LD + co] = wmma::__float_to_tf32(w[idx]);
    }
    if (tid < COUT) s_bias[tid] = bias[tid];

    // ---- Stage input halo: [hr][hc][ci], zero outside the input -------------
    constexpr int HALO_PLANE = HALO_H * HALO_W;
    for (int idx = tid; idx < CIN * HALO_PLANE; idx += NTHREADS) {
        int ci  = idx / HALO_PLANE;
        int rem = idx - ci * HALO_PLANE;
        int hr  = rem / HALO_W;
        int hc  = rem - hr * HALO_W;
        int gy  = oh0 + hr;
        int gx  = ow0 + hc;
        float v = 0.0f;
        if (gy < H && gx < W) {
            v = x[((size_t)(n * CIN + ci) * H + gy) * W + gx];
        }
        s_halo[(hr * HALO_W + hc) * HALO_CP + ci] = wmma::__float_to_tf32(v);
    }
    __syncthreads();

    // ---- Warp-level implicit GEMM: 16 pixels x 64 channels, K = 144 --------
    const int hrow = warp >> 1;            // local output row in tile (0..3)
    const int wcol = (warp & 1) * 16;      // local output col base (0 or 16)
    float* A_w = s_stg + warp * STG_WARP;  // A tile reuses this warp's staging area

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

    const int jj = lane & 7;   // k offset within a k-step
    const int ib = lane >> 3;  // 0..3

    for (int kk = 0; kk < KSTEPS; ++kk) {
        const int k   = kk * 8 + jj;
        const int ci  = k / 9;
        const int rem = k - ci * 9;
        const int kh  = rem / 3;
        const int kw  = rem - kh * 3;

        // Gather 16x8 A tile (pixel i, k-index jj) from the halo.
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int i = ib + 4 * t;
            A_w[i * 8 + jj] =
                s_halo[((hrow + kh) * HALO_W + (wcol + i + kw)) * HALO_CP + ci];
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
        wmma::load_matrix_sync(af, A_w, 8);
        __syncwarp();

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
            wmma::load_matrix_sync(bf, s_B + kk * 8 * B_LD + j * 16, B_LD);
            wmma::mma_sync(acc[j], af, bf, acc[j]);
        }
    }

    // ---- Epilogue: channel-min of (acc + bias), then tanh(tanh(.)) ----------
    // Lane mapping: row r = pixel within the warp's 16-pixel M-tile,
    // h = channel parity. Each lane covers 16 channels per 32-channel pass.
    const int r = lane >> 1;
    const int h = lane & 1;
    float mval = INFINITY;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        __syncwarp();
        wmma::store_matrix_sync(s_stg + warp * STG_WARP,      acc[2 * p],     STG_LD, wmma::mem_row_major);
        wmma::store_matrix_sync(s_stg + warp * STG_WARP + 16, acc[2 * p + 1], STG_LD, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int col = 2 * c + h;   // staged column 0..31 within this pass
            float v = s_stg[warp * STG_WARP + r * STG_LD + col] + s_bias[p * 32 + col];
            mval = fminf(mval, v);
        }
    }

    mval = fminf(mval, __shfl_xor_sync(0xffffffffu, mval, 1));

    if (h == 0) {
        const int oh = oh0 + hrow;
        const int ow = ow0 + wcol + r;
        if (oh < Hout && ow < Wout) {
            out[((size_t)n * Hout + oh) * Wout + ow] = tanhf(tanhf(mval));
        }
    }
}

torch::Tensor conv_min_tanh_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N, C, H, W]");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.size(1) == CIN, "x must have Cin == 16");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == COUT && weight.size(1) == CIN &&
                weight.size(2) == KS && weight.size(3) == KS,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");
    TORCH_CHECK((CIN * KS * KS) % 8 == 0, "Cin*9 must be divisible by 8");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int Hout = H - KS + 1;
    const int Wout = W - KS + 1;
    TORCH_CHECK(N > 0 && Hout > 0 && Wout > 0, "invalid input shape");

    auto out = torch::empty({N, 1, Hout, Wout}, x.options());

    dim3 grid((Wout + TILE_W - 1) / TILE_W, (Hout + TILE_H - 1) / TILE_H, N);
    dim3 block(NTHREADS);

    cudaFuncSetAttribute(conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)SMEM_BYTES);

    conv_min_tanh_kernel<<<grid, block, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), H, W, Hout, Wout);

    return out;
}
"""

conv_min_tanh = load_inline(
    name="conv_min_tanh_tf32_v1",
    cpp_sources=conv_min_tanh_cpp,
    cuda_sources=conv_min_tanh_cuda_src,
    functions=["conv_min_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (with bias) -> tanh -> tanh.
    The convolution (TF32 implicit GEMM on tensor cores), bias add, channel-min,
    and both tanh calls run in a single fused CUDA kernel. The 2.1 GB conv
    intermediate is never materialized.
    nn.Conv2d is kept only to own the weight and bias parameters.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_min_tanh.conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width, device="cuda")]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
