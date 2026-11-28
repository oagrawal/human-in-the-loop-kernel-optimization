import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused TF32 WMMA implicit-GEMM convolution (16->64, 3x3) with the channel-wise
# min(y + b) reduction and tanh(tanh(.)) epilogue performed on-chip.
# The 64-channel conv output is never written to DRAM.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

// Specialised to: Cin=16, Cout=64, K=3, H=W=256 -> 254x254.
// CTA tile: 2 output rows x 64 output columns = 128 pixels, 8 warps (16 pixels each).
// Every CTA holds all 64 output channels, so the channel-wise min/bias/tanh^2
// epilogue runs in shared memory / registers.
#define KDIM   144          // 16 * 3 * 3 (reduction dimension)
#define CO     64           // output channels
#define LDB    68           // padded leading dim (multiple of 4 floats, 16B-aligned rows)
#define NPIX   128          // pixels per CTA
#define KSTEP  8            // wmma tf32 k-depth

__global__ void __launch_bounds__(256)
conv_min_bias_tanh2_kernel(const float* __restrict__ x,      // [N,16,256,256] NCHW
                           const float* __restrict__ w,      // [64,16,3,3] = [64][144]
                           const float* __restrict__ bias,   // [64]
                           float* __restrict__ out,          // [N,1,254,254]
                           int N) {
    // sB (39168 B) holds TF32 weights during the K loop and is reused
    // as the fp32 accumulator tile [128][68] for the epilogue.
    __shared__ __align__(32) float sB[KDIM * LDB];
    __shared__ __align__(32) float sA[NPIX * KSTEP];   // im2col tile (4 KB)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int n    = blockIdx.z;
    const int oh0  = blockIdx.y * 2;      // output rows oh0, oh0+1
    const int ow0  = blockIdx.x * 64;     // 64 output columns (last tile masked)

    // Stage weights once: sB[k*LDB + co] = tf32(w[co*144 + k]).
    for (int idx = tid; idx < CO * KDIM; idx += 256) {
        int co = idx / KDIM;
        int k  = idx - co * KDIM;
        sB[k * LDB + co] = wmma::__float_to_tf32(w[idx]);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(acc[i], 0.0f);

    for (int s = 0; s < KDIM / KSTEP; ++s) {
        // Build im2col tile: sA[p*8 + j] = x[n, ci, oh+kh, ow+kw], k = 8s + j.
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int e   = tid + r * 256;      // 0..1023
            int p   = e >> 3;             // pixel within tile
            int j   = e & 7;              // k within step
            int k   = s * KSTEP + j;
            int ci  = k / 9;
            int rem = k - ci * 9;
            int kh  = rem / 3;
            int kw  = rem - kh * 3;
            int oh  = oh0 + (p >> 6);
            int ow  = ow0 + (p & 63) + kw;
            float v = 0.0f;
            if (ow < 256) v = x[((n * 16 + ci) * 256 + (oh + kh)) * 256 + ow];
            sA[e] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
        wmma::load_matrix_sync(a, sA + warp * 16 * KSTEP, KSTEP);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
            wmma::load_matrix_sync(b, sB + s * KSTEP * LDB + nt * 16, LDB);
            wmma::mma_sync(acc[nt], a, b, acc[nt]);
        }
        __syncthreads();
    }

    // Epilogue: spill accumulators [pixel][channel] into the (now free) weight buffer.
    float* sAcc = sB;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        wmma::store_matrix_sync(sAcc + warp * 16 * LDB + nt * 16, acc[nt], LDB,
                                wmma::mem_row_major);
    __syncthreads();

    // Two threads per pixel; each handles 32 interleaved channels, then shuffle-combine.
    const int p = tid >> 1;
    const int h = tid & 1;
    float m = INFINITY;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        int c = 2 * i + h;
        m = fminf(m, sAcc[p * LDB + c] + __ldg(bias + c));
    }
    m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));

    if (h == 0) {
        int oh = oh0 + (p >> 6);
        int ow = ow0 + (p & 63);
        if (ow < 254)
            out[((size_t)n * 254 + oh) * 254 + ow] = tanhf(tanhf(m));
    }
}

torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == 16 && x.size(2) == 256 && x.size(3) == 256,
                "x must be [N,16,256,256]");
    TORCH_CHECK(w.numel() == 64 * 144 && bias.numel() == 64, "weight/bias shape mismatch");

    const int64_t N = x.size(0);
    auto out = torch::empty({N, 1, 254, 254}, x.options());
    if (N == 0) return out;

    dim3 grid(4, 127, (unsigned)N);   // 4 column tiles (256 cols, 254 valid), 127 row pairs
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_bias_tanh2_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), (int)N);
    return out;
}
"""

cpp_src = (
    "torch::Tensor conv_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"
)

fused = load_inline(
    name="conv_min_bias_tanh2_wmma",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["conv_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (16->64, 3x3) fused with channel-wise min(y + b), then tanh(tanh(.)).
    A single custom kernel: TF32 WMMA implicit GEMM with the channel reduction
    performed in the epilogue, so the large conv output is never materialized.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused

    def forward(self, x):
        return self.fused.conv_min_bias_tanh2_cuda(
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
