import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;

#define CIN 16
#define COUT 64
#define TILE_W 64
#define ROWS_PER_BLOCK 16
#define HALO_W (TILE_W + 2)
#define NTHREADS 128
#define CS_STRIDE 68                      // padded accumulator row stride (multiple of 4 for wmma)

#define W_ELEMS (9 * CIN * COUT)          // weights  [tap][k][n]
#define H_ELEMS (3 * HALO_W * CIN)        // halo ring [slot][col][k]
#define C_ELEMS (TILE_W * CS_STRIDE)      // accum    [pixel][n], padded
#define SMEM_BYTES ((W_ELEMS + H_ELEMS + C_ELEMS) * (int)sizeof(float))

__global__ void __launch_bounds__(NTHREADS)
fused_conv_min_tanh2_kernel(const float* __restrict__ x,
                            const float* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            int N, int H, int W, int OH, int OW) {
    extern __shared__ __align__(128) float smem[];
    float* Ws = smem;
    float* Hs = Ws + W_ELEMS;
    float* Cs = Hs + H_ELEMS;

    const int tid = threadIdx.x;
    const int tileX = blockIdx.x;
    const int rowGroup = blockIdx.y;
    const int n = blockIdx.z;
    const int x0 = tileX * TILE_W;
    const int oy0 = rowGroup * ROWS_PER_BLOCK;

    // Load weights once: global w[no][k][kh][kw] -> Ws[(tap*CIN + k)*COUT + no]
    for (int g = tid; g < W_ELEMS; g += NTHREADS) {
        int no = g / (CIN * 9);
        int rem = g - no * (CIN * 9);
        int k = rem / 9;
        int tap = rem - k * 9;
        Ws[(tap * CIN + k) * COUT + no] = w[g];
    }

    // Load one NCHW input row (all channels, halo columns) into its ring slot.
    auto load_row = [&](int iy, int slot) {
        float* dst = Hs + slot * (HALO_W * CIN);
        for (int e = tid; e < HALO_W * CIN; e += NTHREADS) {
            int j = e % HALO_W;
            int k = e / HALO_W;
            int ix = x0 + j;
            float v = 0.f;
            if (iy < H && ix < W)
                v = x[((size_t)(n * CIN + k) * H + iy) * W + ix];
            dst[j * CIN + k] = v;
        }
    };

    // Prime the ring with the three input rows needed by the first output row.
    load_row(oy0,     oy0 % 3);
    load_row(oy0 + 1, (oy0 + 1) % 3);
    load_row(oy0 + 2, (oy0 + 2) % 3);

    const int warp = tid >> 5;      // warp w owns tile pixels [16w, 16w+16)
    const int pix  = tid >> 1;      // epilogue: pixel handled by this thread pair
    const int half = tid & 1;       // epilogue: even/odd channel parity

    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        const int oy = oy0 + r;
        if (oy >= OH) break;        // block-uniform exit

        if (r > 0) {
            __syncthreads();                       // previous iteration finished reading Hs/Cs
            load_row(oy + 2, (oy + 2) % 3);        // slide ring by one row
        }
        __syncthreads();                           // halo ring ready

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) wmma::fill_fragment(acc[t], 0.0f);

        #pragma unroll 1
        for (int kh = 0; kh < 3; ++kh) {
            const float* hrow = Hs + ((oy + kh) % 3) * (HALO_W * CIN);
            for (int kw = 0; kw < 3; ++kw) {
                const int tap = kh * 3 + kw;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    // A[p][kk] = input(pixel 16*warp+p+kw, channel 8*ks+kk)
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
                    wmma::load_matrix_sync(a, hrow + (warp * 16 + kw) * CIN + ks * 8, CIN);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        // B[kk][nn] = weight(out 16*nt+nn, channel 8*ks+kk, tap)
                        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                        wmma::load_matrix_sync(b, Ws + (tap * CIN + ks * 8) * COUT + nt * 16, COUT);
                        wmma::mma_sync(acc[nt], a, b, acc[nt]);
                    }
                }
            }
        }

        // Stage the 64x64 conv tile in shared memory (padded stride) for the min epilogue.
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            wmma::store_matrix_sync(Cs + (warp * 16) * CS_STRIDE + nt * 16, acc[nt],
                                    CS_STRIDE, wmma::mem_row_major);
        __syncthreads();

        // Each thread pair reduces one pixel over all 64 channels:
        // thread half=h handles channels ch = 2*c + h (interleaved), which keeps
        // the shared-memory reads at ~2-way conflicts instead of 32-way.
        const float* crow = Cs + pix * CS_STRIDE;
        float m = INFINITY;
        #pragma unroll 8
        for (int c = 0; c < 32; ++c) {
            const int ch = 2 * c + half;
            m = fminf(m, crow[ch] + __ldg(bias + ch));
        }
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));

        if (half == 0) {
            int ox = x0 + pix;
            if (ox < OW)
                out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(m));
        }
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda(), "all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "all inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N,16,H,W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN && w.size(2) == 3 && w.size(3) == 3,
                "w must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int N = (int)x.size(0), H = (int)x.size(2), W = (int)x.size(3);
    const int OH = H - 2, OW = W - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 conv");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N == 0) return out;

    dim3 grid((OW + TILE_W - 1) / TILE_W, (OH + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, N);
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaFuncSetAttribute(fused_conv_min_tanh2_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    fused_conv_min_tanh2_kernel<<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, H, W, OH, OW);
    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_v6",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-std=c++17"],
)


class ModelNew(nn.Module):
    """
    3x3 convolution (16 -> 64) fused with the channel-wise min, bias add and
    double tanh. The 64-channel conv output is never written to global memory:
    tensor-core WMMA (TF32) computes each tile, and the min reduction runs in
    the epilogue from shared memory.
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
