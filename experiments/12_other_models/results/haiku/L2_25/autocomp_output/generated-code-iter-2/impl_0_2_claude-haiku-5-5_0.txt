import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh.
#
# The conv is an implicit GEMM on tensor cores (WMMA m16n16k8, TF32 inputs, FP32
# accumulate). Pixels are M, the 64 output channels are N, and K = 9 taps x 16
# channels = 144, ordered as k = tap*16 + c.
#
# Block: 256 threads = 8 warps, one image, an 8-row x 32-column output tile.
# Warp w owns output row oy0 + w. Each warp has 2 M-fragments (16 pixels each)
# and 4 N-fragments (16 channels each), so 8 FP32 accumulator fragments live in
# registers across the whole K loop.
#
# The 10x34x16 input halo is staged in channel-last shared memory, already
# rounded to TF32. A fragments are read straight from shared memory, and B
# fragments come from a [144][64] TF32 weight matrix packed each forward.
# The per-channel bias is added, then the min over channels is taken per
# pixel, and tanh(tanh(.)) is applied in the epilogue. The 64-channel
# intermediate never goes to global memory.

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <mma.h>

using namespace nvcuda;

#define CIN 16
#define KOUT 64
#define KS 3
#define KTOT (CIN * KS * KS)          // 144
#define TILE_W 32
#define TILE_H 8
#define HALO_W (TILE_W + KS - 1)      // 34
#define HALO_H (TILE_H + KS - 1)      // 10
#define NTHREADS 256
#define NWARPS (NTHREADS / 32)        // 8
#define SCR_LD 20                     // padded leading dim of per-warp scratch

// Round-to-nearest truncation of FP32 mantissa to TF32 (10-bit mantissa).
__device__ __forceinline__ float to_tf32(float x) {
    unsigned int u = __float_as_uint(x);
    u = (u + 0x1000u) & 0xFFFFE000u;
    return __uint_as_float(u);
}

// Pack weights [64][16][3][3] -> wT[144][64] (row-major, TF32),
// with wT[(tap*16 + c)*64 + n] = w[n][c][ky][kx], tap = ky*3 + kx.
__global__ void pack_weights_tf32_kernel(const float* __restrict__ w,
                                         float* __restrict__ wT)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // i = k*64 + n
    if (i >= KTOT * KOUT) return;
    const int n   = i % KOUT;
    const int k   = i / KOUT;
    const int tap = k / CIN;
    const int c   = k % CIN;
    wT[i] = to_tf32(w[(n * CIN + c) * (KS * KS) + tap]);
}

__global__ void __launch_bounds__(NTHREADS)
fused_conv_min_tanh_wmma_kernel(const float* __restrict__ x,
                                const float* __restrict__ wT,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int H, int W, int OH, int OW)
{
    // Channel-last halo: s_halo[row][col][c], TF32-rounded, zero outside the image.
    __shared__ __align__(128) float s_halo[HALO_H * HALO_W * CIN];
    // Per-warp 16x16 scratch (padded ld) for accumulator spill during the epilogue.
    __shared__ __align__(128) float s_scr[NWARPS][16 * SCR_LD];

    const int n   = blockIdx.z;
    const int oy0 = blockIdx.y * TILE_H;
    const int ox0 = blockIdx.x * TILE_W;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Stage halo: consecutive threads take consecutive channels of the same pixel ----
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int i = tid; i < HALO_H * HALO_W * CIN; i += NTHREADS) {
        const int c   = i % CIN;
        const int pix = i / CIN;
        const int r   = pix / HALO_W;
        const int col = pix - r * HALO_W;
        const int gy  = oy0 + r;
        const int gx  = ox0 + col;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_halo[i] = to_tf32(v);
    }
    __syncthreads();

    // ---- Implicit GEMM: 8 accumulator fragments per warp ----
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[2][4];
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
        for (int nf = 0; nf < 4; ++nf)
            wmma::fill_fragment(acc[mf][nf], 0.f);

    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b[4];

#pragma unroll
    for (int tap = 0; tap < KS * KS; ++tap) {
        const int ky = tap / KS;
        const int kx = tap - ky * KS;
#pragma unroll
        for (int c0 = 0; c0 < CIN; c0 += 8) {
            // A: pixels (M) x 8 channels (K) for this tap; pixel stride = CIN floats.
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
                const float* ptr = s_halo + ((warp + ky) * HALO_W + mf * 16 + kx) * CIN + c0;
                wmma::load_matrix_sync(a[mf], ptr, CIN);
            }
            // B: 8 channels (K) x 16 output channels (N); row stride = KOUT floats.
#pragma unroll
            for (int nf = 0; nf < 4; ++nf) {
                const float* ptr = wT + (tap * CIN + c0) * KOUT + nf * 16;
                wmma::load_matrix_sync(b[nf], ptr, KOUT);
            }
#pragma unroll
            for (int mf = 0; mf < 2; ++mf)
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                    wmma::mma_sync(acc[mf][nf], a[mf], b[nf], acc[mf][nf]);
        }
    }

    // ---- Epilogue: bias, min over channels, double tanh ----
    // Lane l handles pixel p = l>>1 and channel half h = l&1 (8 channels per fragment).
    const int lane_p = lane >> 1;
    const int lane_h = lane & 1;
    const int oy = oy0 + warp;
    float* scr = s_scr[warp];
    const float INF = __int_as_float(0x7f800000);

#pragma unroll
    for (int mf = 0; mf < 2; ++mf) {
        float m = INF;
#pragma unroll
        for (int nf = 0; nf < 4; ++nf) {
            wmma::store_matrix_sync(scr, acc[mf][nf], SCR_LD, wmma::mem_row_major);
            __syncwarp();
            const float* br = bias + nf * 16 + lane_h * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // Bias must be added before the min, since it varies per channel.
                m = fminf(m, scr[lane_p * SCR_LD + lane_h * 8 + j] + __ldg(br + j));
            }
            __syncwarp();
        }
        // Combine the two channel halves of each pixel.
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane_h == 0) {
            const int ox = ox0 + mf * 16 + lane_p;
            if (oy < OH && ox < OW) {
                out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(m));
            }
        }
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

    auto stream = at::cuda::getCurrentCUDAStream();

    // Pack weights into TF32 [144][64] matrix (about 37 KB, negligible cost).
    auto wT = torch::empty({KTOT, KOUT}, weight.options());
    const int pack_threads = 256;
    const int pack_blocks = (KTOT * KOUT + pack_threads - 1) / pack_threads;
    pack_weights_tf32_kernel<<<pack_blocks, pack_threads, 0, stream>>>(
        weight.data_ptr<float>(), wT.data_ptr<float>());

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 grid((OW + TILE_W - 1) / TILE_W, (OH + TILE_H - 1) / TILE_H, N);
    dim3 block(NTHREADS);

    fused_conv_min_tanh_wmma_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        wT.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW);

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
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh, fused into one
    custom CUDA kernel. The conv runs as an implicit GEMM on tensor cores
    (TF32 inputs, FP32 accumulate). The conv parameters stay in nn.Conv2d so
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
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
