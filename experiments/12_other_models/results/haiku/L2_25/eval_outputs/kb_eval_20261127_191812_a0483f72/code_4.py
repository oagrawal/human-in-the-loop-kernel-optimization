import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: valid 3x3 conv (16 -> 64 channels, TF32 tensor cores via mma.sync m16n8k8)
# + channel-wise min over (conv + bias) + tanh(tanh(.)).
# The 64-channel conv output never leaves the SM. The NCHW input is read directly.
#
# Tiling: each block computes an 8-row x 32-col output tile (256 pixels) for one image.
#   - 8 warps, warp w owns output row w of the tile (2 m-tiles of 16 pixels each).
#   - The input halo (16 ch x 10 x 34, tf32-rounded) is staged in shared memory.
#   - Weights are staged transposed as Bs[cout][k], k = (kh*3+kw)*16 + cin, tf32-rounded.
#   - K = 144 is consumed in 18 k-steps of 8, so the A fragment offsets are compile-time.
# Epilogue: the mma accumulator layout puts 16 channels of a pixel in each quad of lanes.
#   Each thread adds bias, takes a local min, and the quad is reduced with xor shuffles 1 and 2.
#   Then tanh is applied twice and one float per pixel is written.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define CIN 16
#define COUT 64
#define KSZ 3
#define TILE_H 8
#define TILE_W 32
#define HALO_H (TILE_H + KSZ - 1)    // 10
#define HALO_W (TILE_W + KSZ - 1)    // 34
#define CIN_STRIDE 344               // 10*34 = 340, padded for conflict-free A loads
#define K_PAD 148                    // 144 K-values, padded for conflict-free B loads
#define THREADS 256                  // 8 warps; warp w owns output row w of the tile
#define SMEM_FLOATS (CIN * CIN_STRIDE + COUT * K_PAD)

__device__ __forceinline__ uint32_t to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(THREADS, 2)
conv_min_bias_tanh2_mma_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               const float* __restrict__ bias,
                               float* __restrict__ out,
                               int N, int H, int W, int OH, int OW,
                               int tiles_h, int tiles_w)
{
    extern __shared__ float smem[];
    float* halo = smem;                       // [CIN][CIN_STRIDE]
    float* Bs   = smem + CIN * CIN_STRIDE;    // [COUT][K_PAD]

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;                // also the output row inside the tile
    const int g    = lane >> 2;               // mma groupID
    const int t    = lane & 3;                // mma threadID_in_group

    // Decode block -> (n, tile_h, tile_w)
    const int tile_idx = blockIdx.x;
    const int tw = tile_idx % tiles_w;
    const int tmp = tile_idx / tiles_w;
    const int th = tmp % tiles_h;
    const int n  = tmp / tiles_h;
    const int h0 = th * TILE_H;
    const int w0 = tw * TILE_W;

    // ---- Stage input halo (NCHW, tf32-rounded, zero outside the image) ----
    for (int idx = tid; idx < CIN * HALO_H * HALO_W; idx += THREADS) {
        const int ci  = idx / (HALO_H * HALO_W);
        const int rem = idx - ci * (HALO_H * HALO_W);
        const int r   = rem / HALO_W;
        const int c   = rem - r * HALO_W;
        const int gh  = h0 + r;
        const int gw  = w0 + c;
        float v = 0.f;
        if (gh < H && gw < W)
            v = x[(((size_t)n * CIN + ci) * H + gh) * W + gw];
        halo[ci * CIN_STRIDE + r * HALO_W + c] = __uint_as_float(to_tf32(v));
    }

    // ---- Stage weights: Bs[co][kk*16 + ci] = w[co][ci][kh][kw] (tf32-rounded) ----
    for (int idx = tid; idx < COUT * CIN * KSZ * KSZ; idx += THREADS) {
        const int co  = idx / (CIN * KSZ * KSZ);
        const int rem = idx - co * (CIN * KSZ * KSZ);
        const int ci  = rem / (KSZ * KSZ);
        const int kk  = rem - ci * (KSZ * KSZ);
        const int k   = kk * CIN + ci;
        Bs[co * K_PAD + k] = __uint_as_float(to_tf32(w[idx]));
    }

    __syncthreads();

    // ---- Implicit GEMM: acc[mt][nt] is a 16(pixels) x 8(channels) tile ----
    float acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[mt][nt][e] = 0.f;

    const int T0 = t * CIN_STRIDE + warp * HALO_W + g;

    #pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
        const int kh = kk / KSZ;
        const int kw = kk % KSZ;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int s = kk * 2 + half;                 // k-step: k0 = 8*s
            const int base = T0 + half * 8 * CIN_STRIDE + kh * HALO_W + kw;

            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                a[mt][0] = __float_as_uint(halo[base + mt * 16]);
                a[mt][1] = __float_as_uint(halo[base + 8 + mt * 16]);
                a[mt][2] = __float_as_uint(halo[base + 4 * CIN_STRIDE + mt * 16]);
                a[mt][3] = __float_as_uint(halo[base + 4 * CIN_STRIDE + 8 + mt * 16]);
            }

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const float* br = Bs + (nt * 8 + g) * K_PAD + s * 8 + t;
                const uint32_t b0 = __float_as_uint(br[0]);
                const uint32_t b1 = __float_as_uint(br[4]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    mma_tf32_m16n8k8(acc[mt][nt], a[mt], b0, b1);
            }
        }
    }

    // ---- Fused epilogue: + bias, min over channels, tanh twice ----
    float bv[8][2];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e)
            bv[nt][e] = bias[nt * 8 + 2 * t + e];

    const int oh = h0 + warp;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float m = INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                    m = fminf(m, acc[mt][nt][2 * j + e] + bv[nt][e]);

            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 2));

            const int ow = w0 + mt * 16 + g + 8 * j;
            if (t == 0 && oh < OH && ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
            }
        }
    }
}

torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "conv_min_bias_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "conv_min_bias_tanh2: w must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "conv_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_min_bias_tanh2: x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "conv_min_bias_tanh2: w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "conv_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(), "conv_min_bias_tanh2: x must be contiguous NCHW");
    TORCH_CHECK(x.size(1) == CIN, "conv_min_bias_tanh2: C_in must be 16");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == KSZ && w.size(3) == KSZ && w.is_contiguous(),
                "conv_min_bias_tanh2: w must be contiguous [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT && bias.is_contiguous(),
                "conv_min_bias_tanh2: bias must be contiguous with 64 elements");

    const int64_t N = x.size(0);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t OH = H - KSZ + 1;
    const int64_t OW = W - KSZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "conv_min_bias_tanh2: input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int tiles_h = (int)((OH + TILE_H - 1) / TILE_H);
    const int tiles_w = (int)((OW + TILE_W - 1) / TILE_W);
    const int64_t blocks = N * tiles_h * tiles_w;
    if (blocks == 0) return out;

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(conv_min_bias_tanh2_mma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_bias_tanh2_mma_kernel<<<(unsigned int)blocks, THREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)N, (int)H, (int)W, (int)OH, (int)OW,
        tiles_h, tiles_w);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_bias_tanh2_mma_tf32",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
)


class ModelNew(nn.Module):
    """
    Valid 3x3 convolution (16 -> 64) followed by channel-wise min, bias add and
    double tanh, computed by a single fused kernel. The convolution uses TF32
    mma.sync tensor cores on an implicit GEMM, and the NCHW input is read directly.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        w = self.conv.weight.contiguous()
        b = self.conv.bias.contiguous()
        return self.fused.conv_min_bias_tanh2_cuda(x, w, b)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
