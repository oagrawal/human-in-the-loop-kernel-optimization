import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused implicit-GEMM convolution on TF32 WMMA tensor cores, with the per-pixel
# channel min (bias folded in), followed by tanh(tanh(.)) in the epilogue.
#   x:     [N, 16, H, W]  float32, contiguous NCHW
#   wpack: [9, 16, 64]    float32, wpack[ky*3+kx][ci][co] = W[co][ci][ky][kx]
#   bias:  [64]           float32
#   out:   [N, 1, H-2, W-2]
# The 64-channel conv output for each pixel is never written to DRAM.
conv_min_tanh2_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN 16
#define COUT 64
#define KSZ 3
#define TILE_W 64          // output pixels per block (along a row)
#define WIN_W 66           // input window columns = TILE_W + KSZ - 1
#define CPAD 68            // padded row stride of the epilogue smem tile

__global__ void __launch_bounds__(128)
conv_min_tanh2_wmma_kernel(const float* __restrict__ x,
                           const float* __restrict__ wpack,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int H, int W, int OH, int OW) {
    __shared__ __align__(128) float sA[KSZ * WIN_W * CIN];   // 3 x 66 x 16 input window
    __shared__ __align__(128) float sC[TILE_W * CPAD];       // 64 pixels x 64 channels (padded)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int ox0  = blockIdx.x * TILE_W;
    const int oy   = blockIdx.y;
    const int n    = blockIdx.z;

    // 1) Load the 3 x 66 x 16 input window into smem as [row][col][ci].
    //    Consecutive threads map to consecutive columns -> coalesced global reads.
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int idx = tid; idx < KSZ * CIN * WIN_W; idx += 128) {
        const int c    = idx % WIN_W;
        const int rest = idx / WIN_W;
        const int ci   = rest % CIN;
        const int r    = rest / CIN;
        const int gx   = ox0 + c;
        float v = 0.f;
        if (gx < W) {
            v = __ldg(xn + ((size_t)ci * H + (oy + r)) * W + gx);
        }
        sA[(r * WIN_W + c) * CIN + ci] = v;
    }
    __syncthreads();

    // 2) Implicit GEMM: M = 64 pixels (4 warps x 16), N = 64 channels (4 x 16), K = 144.
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        wmma::fill_fragment(acc[nt], 0.0f);
    }

#pragma unroll
    for (int t = 0; t < KSZ * KSZ; ++t) {
        const int ky = t / KSZ;
        const int kx = t % KSZ;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
            // pixel i of this warp -> window column (warp*16 + i + kx), row ky, channels 8s..8s+7
            wmma::load_matrix_sync(a, sA + ((ky * WIN_W) + warp * 16 + kx) * CIN + 8 * s, CIN);
#pragma unroll
            for (int e = 0; e < a.num_elements; ++e) {
                a.x[e] = wmma::__float_to_tf32(a.x[e]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                wmma::load_matrix_sync(b, wpack + (t * CIN + 8 * s) * COUT + nt * 16, COUT);
#pragma unroll
                for (int e = 0; e < b.num_elements; ++e) {
                    b.x[e] = wmma::__float_to_tf32(b.x[e]);
                }
                wmma::mma_sync(acc[nt], a, b, acc[nt]);
            }
        }
    }

    // 3) Epilogue: accumulators -> smem tile sC[pixel][co].
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        wmma::store_matrix_sync(sC + (warp * 16) * CPAD + nt * 16, acc[nt], CPAD,
                                wmma::mem_row_major);
    }
    __syncthreads();

    // 4) Two threads per pixel, each covering 32 channels:
    //    m = min_c (conv[c] + bias[c]); combine halves; apply tanh(tanh(m)).
    const int p  = tid >> 1;
    const int h  = tid & 1;
    const int px = ox0 + p;

    float m = INFINITY;
    const float* row = sC + p * CPAD + h * 32;
    const float* bb  = bias + h * 32;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
        m = fminf(m, row[j] + __ldg(bb + j));
    }
    const float mo = __shfl_xor_sync(0xffffffffu, m, 1);
    m = fminf(m, mo);

    if (h == 0 && px < OW) {
        out[((size_t)n * OH + oy) * OW + px] = tanhf(tanhf(m));
    }
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor wpack, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wpack.is_cuda(), "wpack must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wpack.scalar_type() == torch::kFloat32, "wpack must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(wpack.is_contiguous(), "wpack must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.size(1) == CIN, "x channels must be 16");
    TORCH_CHECK(wpack.numel() == KSZ * KSZ * CIN * COUT, "wpack has wrong size");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int N  = (int)x.size(0);
    const int H  = (int)x.size(2);
    const int W  = (int)x.size(3);
    const int OH = H - (KSZ - 1);
    const int OW = W - (KSZ - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 conv");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N == 0) return out;

    dim3 grid((OW + TILE_W - 1) / TILE_W, OH, N);
    dim3 block(128);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_tanh2_wmma_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        wpack.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW);

    return out;
}
"""

conv_min_tanh2_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor wpack, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv_min_tanh2_wmma",
    cpp_sources=conv_min_tanh2_cpp_source,
    cuda_sources=conv_min_tanh2_source,
    functions=["conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, valid) followed by channel-wise min (with conv bias folded in)
    and double tanh. The convolution is an implicit GEMM on TF32 tensor cores
    (WMMA), and the min/bias/tanh epilogue is fused into the same kernel so the
    full conv output is never written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        # wpack[tap][ci][co] = W[co][ci][ky][kx], tap = ky*K + kx
        w = self.conv.weight.permute(2, 3, 1, 0).reshape(
            self.conv.kernel_size[0] * self.conv.kernel_size[1],
            self.conv.in_channels,
            self.conv.out_channels,
        ).contiguous()
        bias = self.conv.bias.contiguous()
        return self.fused.conv_min_tanh2_cuda(x, w, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
