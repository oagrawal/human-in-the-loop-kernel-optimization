import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

fused_conv_cpp = r"""
#include <torch/extension.h>
torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
"""

fused_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <algorithm>

using namespace nvcuda;

// Specialization: Cin=16, Cout=64, K=3 (valid conv, stride 1)
constexpr int CIN     = 16;
constexpr int COUT    = 64;
constexpr int KSZ     = 3;
constexpr int KTOT    = CIN * KSZ * KSZ;   // 144 = GEMM K
constexpr int TW      = 64;                // output pixels per tile (one row segment)
constexpr int THREADS = 128;               // 4 warps, each owns 16 pixels
constexpr int LDA     = 68;                // A_s stride: A_s[k][pixel]  (col_major A)
constexpr int LDB     = 72;                // B_s stride: B_s[k][channel] (row_major B)
constexpr int LDC     = 68;                // C_s stride: C_s[channel][pixel] (col_major store)

constexpr int B_OFF    = 0;
constexpr int A_OFF    = KTOT * LDB;             // 10368 floats (32B aligned)
constexpr int BIAS_OFF = A_OFF + KTOT * LDA;     // 20160 floats
constexpr int SMEM_FLOATS = BIAS_OFF + COUT;     // 20224 floats = ~79 KB

__global__ void __launch_bounds__(THREADS)
fused_conv_min_tanh_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int N, int H, int W, int OH, int OW, int TPR, int total_tiles) {
    extern __shared__ __align__(128) float smem[];
    float* B_s    = smem + B_OFF;
    float* A_s    = smem + A_OFF;
    float* bias_s = smem + BIAS_OFF;
    float* C_s    = A_s;   // accumulator staging reuses A_s after a barrier

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    // Stage weights once per block: B_s[k][n] = tf32(w[n*144 + k])
    for (int i = tid; i < COUT * KTOT; i += THREADS) {
        const int n = i / KTOT;
        const int k = i - n * KTOT;
        B_s[k * LDB + n] = wmma::__float_to_tf32(w[i]);
    }
    if (tid < COUT) bias_s[tid] = bias[tid];
    __syncthreads();

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int n    = tile / (OH * TPR);
        const int rem  = tile - n * (OH * TPR);
        const int oh   = rem / TPR;
        const int ow0  = (rem - oh * TPR) * TW;

        // ---- Build im2col tile A_s[k][p] (TF32-rounded), zero outside the valid range
        #pragma unroll 4
        for (int i = tid; i < KTOT * TW; i += THREADS) {
            const int k = i / TW;
            const int p = i - k * TW;
            const int ow = ow0 + p;
            float v = 0.f;
            if (ow < OW) {
                const int c  = k / 9;
                const int r  = k - c * 9;
                const int kh = r / 3;
                const int kw = r - kh * 3;
                const int ih = oh + kh;
                const int iw = ow + kw;
                v = x[((n * CIN + c) * H + ih) * W + iw];
            }
            A_s[k * LDA + p] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        // ---- Tensor-core main loop: 18 K-steps of 8
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

        #pragma unroll 2
        for (int ks = 0; ks < KTOT / 8; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a_frag;
            wmma::load_matrix_sync(a_frag, A_s + ks * 8 * LDA + warp * 16, LDA);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, B_s + ks * 8 * LDB + j * 16, LDB);
                wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
            }
        }
        __syncthreads();   // all warps finished reading A_s

        // ---- Store accumulators as C_s[channel][pixel]
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(C_s + j * 16 * LDC + warp * 16, acc[j], LDC, wmma::mem_col_major);
        }
        __syncthreads();

        // ---- Fused epilogue: bias add, min over channels, tanh(tanh(.))
        if (tid < TW) {
            const int ow = ow0 + tid;
            if (ow < OW) {
                float m = INFINITY;
                #pragma unroll 8
                for (int c = 0; c < COUT; ++c) {
                    m = fminf(m, C_s[c * LDC + tid] + bias_s[c]);
                }
                out[(n * OH + oh) * OW + ow] = tanhf(tanhf(m));
            }
        }
        __syncthreads();   // C_s/A_s free before next tile's gather
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == KSZ && w.size(3) == KSZ, "w must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - KSZ + 1;
    const int OW = W - KSZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    const int TPR = (OW + TW - 1) / TW;
    const int total_tiles = N * OH * TPR;
    TORCH_CHECK(total_tiles > 0, "empty problem");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(fused_conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);

    int device = 0;
    cudaGetDevice(&device);
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    const int grid = std::min(total_tiles, num_sms * 2);

    fused_conv_min_tanh_kernel<<<grid, THREADS, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        N, H, W, OH, OW, TPR, total_tiles);

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fused_conv_min_tanh_kernel launch failed");
    return out;
}
"""

fused_conv = load_inline(
    name="fused_conv_min_tanh",
    cpp_sources=fused_conv_cpp,
    cuda_sources=fused_conv_cuda,
    functions=["fused_conv_min_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d(16->64, k=3) -> min over channels (with bias) -> tanh -> tanh.
    The convolution, bias add, channel min, and both tanh calls run in one
    CUDA kernel using TF32 tensor cores (implicit GEMM via WMMA). Only the
    [N, 1, OH, OW] result is written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Parameters are kept in nn.Conv2d so initialization matches the original model.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_conv.fused_conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width, device="cuda")]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
