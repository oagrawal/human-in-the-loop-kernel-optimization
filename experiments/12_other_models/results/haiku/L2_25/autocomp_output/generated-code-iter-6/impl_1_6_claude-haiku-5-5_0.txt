import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: implicit-GEMM 3x3 convolution (TF32 WMMA tensor cores) with
# bias, channel-min, and double tanh in the epilogue. The conv output is never
# written to DRAM.
#
#   out[n,0,oh,ow] = tanh(tanh( min_c( conv(x)[n,c,oh,ow] ) ))
#   conv(x) includes the conv bias, so the bias is added before the min.
#
# GEMM mapping per output tile (64 consecutive output pixels in one output row):
#   M = 64 pixels (4 M-tiles of 16), N = 64 out-channels (4 N-tiles of 16),
#   K = 16 in-channels x 9 taps = 144 (18 k-steps of 8).
# 8 warps: warp -> (M-tile = warp & 3, N-tile pair = (warp >> 2) * 2 + {0,1}).
#
# Shared memory:
#   halo[kh][col][c]  : 3 x 66 x 16 floats (pixel-major, tf32-rounded)
#   Bs[tap][khalf][k][oc] : 144 x 64 floats (weights, staged once per block)
#   Cs[pixel][oc]     : 64 x 68 floats (accumulator staging for the epilogue)
#   bs[oc]            : 64 floats (bias)
# The kernel is persistent: each block loops over output tiles with a grid-stride.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <algorithm>

using namespace nvcuda;

#define CIN 16
#define COUT 64
#define KS 3
#define PIX_TILE 64
#define HALO_W 66
#define CS_LD 68
#define THREADS 256

#define HALO_FLOATS (KS * HALO_W * CIN)     // 3168
#define BS_FLOATS   (KS * KS * CIN * COUT)  // 9216
#define CS_FLOATS   (PIX_TILE * CS_LD)      // 4352
#define SMEM_FLOATS (HALO_FLOATS + BS_FLOATS + CS_FLOATS + COUT)
#define SMEM_BYTES  (SMEM_FLOATS * 4)

__global__ void __launch_bounds__(THREADS, 2)
conv_min_bias_tanh2_wmma_kernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int H, int W, int OH, int OW,
                                int tiles_x, int total_tiles) {
    extern __shared__ __align__(128) float smem[];
    float* halo = smem;
    float* Bs   = smem + HALO_FLOATS;
    float* Cs   = Bs + BS_FLOATS;
    float* bs   = Cs + CS_FLOATS;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int mt   = warp & 3;
    const int nt0  = (warp >> 2) * 2;
    const int nt1  = nt0 + 1;
    const int p    = tid >> 2;   // epilogue pixel (0..63)
    const int q    = tid & 3;    // epilogue channel quarter (16 channels each)

    // Stage weights once per block: w is [OC][C][3][3] contiguous.
    // Bs[((tap*2 + khalf)*8 + kk)*COUT + oc] = tf32(w[oc][khalf*8+kk][kh][kw])
    for (int g = tid; g < BS_FLOATS; g += THREADS) {
        int oc  = g / (CIN * 9);
        int rem = g - oc * (CIN * 9);
        int c   = rem / 9;
        int tap = rem - c * 9;
        int idx = ((tap * 2 + (c >> 3)) * 8 + (c & 7)) * COUT + oc;
        Bs[idx] = wmma::__float_to_tf32(w[g]);
    }
    if (tid < COUT) bs[tid] = bias[tid];
    __syncthreads();

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int tx  = tile % tiles_x;
        const int rest = tile / tiles_x;
        const int oh  = rest % OH;
        const int n   = rest / OH;
        const int ow0 = tx * PIX_TILE;

        // Stage the input halo: rows oh..oh+2, cols ow0..ow0+65, all 16 channels.
        // Global reads are coalesced along width; columns >= W are zero-filled.
        for (int idx = tid; idx < HALO_FLOATS; idx += THREADS) {
            int r  = idx / HALO_W;      // r = kh*16 + c
            int j  = idx - r * HALO_W;
            int kh = r >> 4;
            int c  = r & 15;
            int iw = ow0 + j;
            float v = 0.0f;
            if (iw < W) {
                size_t off = ((size_t)(n * CIN + c) * H + (oh + kh)) * W + iw;
                v = x[off];
            }
            halo[(kh * HALO_W + j) * CIN + c] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc0;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        #pragma unroll 1
        for (int tap = 0; tap < 9; ++tap) {
            const int kh = tap / 3;
            const int kw = tap - kh * 3;
            #pragma unroll
            for (int kh2 = 0; kh2 < 2; ++kh2) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b0_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b1_frag;

                // A: pixel rows (stride CIN), 8 channels starting at kh2*8.
                const float* ap = halo + ((kh * HALO_W + mt * 16 + kw) * CIN + kh2 * 8);
                wmma::load_matrix_sync(a_frag, ap, CIN);

                // B: 8 channels x 16 out-channels per N-tile (stride COUT).
                const float* bp = Bs + ((tap * 2 + kh2) * 8) * COUT;
                wmma::load_matrix_sync(b0_frag, bp + nt0 * 16, COUT);
                wmma::load_matrix_sync(b1_frag, bp + nt1 * 16, COUT);

                wmma::mma_sync(acc0, a_frag, b0_frag, acc0);
                wmma::mma_sync(acc1, a_frag, b1_frag, acc1);
            }
        }

        // Spill accumulators to the shared C tile [pixel][oc].
        wmma::store_matrix_sync(Cs + (mt * 16) * CS_LD + nt0 * 16, acc0, CS_LD, wmma::mem_row_major);
        wmma::store_matrix_sync(Cs + (mt * 16) * CS_LD + nt1 * 16, acc1, CS_LD, wmma::mem_row_major);
        __syncthreads();

        // Epilogue: each thread reduces 16 channels of one pixel, combines the
        // four quarters with warp shuffles (lanes 4p..4p+3), then writes.
        // All lanes execute the shuffles; only the final store is predicated.
        const int ow = ow0 + p;
        float m = INFINITY;
        {
            const float* crow = Cs + p * CS_LD + q * 16;
            const float* bq   = bs + q * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                m = fminf(m, crow[i] + bq[i]);
            }
        }
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if (q == 0 && ow < OW) {
            out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
        }
        // No extra sync needed: the next iteration writes halo only after its
        // first __syncthreads, and writes Cs only after that same barrier.
    }
}

torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.size(1) == CIN, "in_channels must be 16");
    TORCH_CHECK(weight.size(0) == COUT && weight.size(1) == CIN &&
                weight.size(2) == KS && weight.size(3) == KS,
                "weight must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int64_t N = x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - (KS - 1);
    const int OW = W - (KS - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int tiles_x = (OW + PIX_TILE - 1) / PIX_TILE;
    const int64_t total_tiles64 = N * (int64_t)OH * tiles_x;
    if (total_tiles64 == 0) return out;

    int dev = x.get_device();
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = (int)std::min<int64_t>(total_tiles64, 2LL * num_sms);
    int total_tiles = (int)total_tiles64;

    cudaFuncSetAttribute((const void*)conv_min_bias_tanh2_wmma_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_bias_tanh2_wmma_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW, tiles_x, total_tiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv_min_bias_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, 16->64, no padding) followed by channel-wise min, tanh, tanh.
    The convolution (TF32 WMMA implicit GEMM), bias add, min, and both tanh
    activations run in a single persistent CUDA kernel.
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
