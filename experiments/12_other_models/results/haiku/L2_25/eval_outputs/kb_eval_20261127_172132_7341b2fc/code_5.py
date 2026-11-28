import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused TF32 Tensor Core implicit-GEMM convolution (3x3, stride 1, no padding)
# with the bias add, channel-wise min, and both tanh calls applied in the epilogue.
# Output: [N, 1, H-2, W-2], identical to the original Conv2d -> min(bias) -> tanh -> tanh.

conv_tc_cpp = r"""
#include <torch/extension.h>
torch::Tensor conv_min_tanh_tc_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
"""

conv_tc_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

constexpr int CIN = 16;
constexpr int COUT = 64;
constexpr int KDIM = CIN * 9;          // 144 = K of the implicit GEMM
constexpr int KSTEP = 8;               // WMMA k-extent for tf32 m16n16k8
constexpr int NKSTEP = KDIM / KSTEP;   // 18
constexpr int BM = 128;                // output pixels per block tile (8 warps x 16)
constexpr int THREADS = 256;
constexpr int LDB = COUT + 8;          // 72: padded row stride of weight tile
constexpr int LDA = BM + 4;            // 132: padded column stride of A tile
constexpr int ROW_GROUPS = 16;         // blocks along H; each loops over its rows
constexpr int SMEM_FLOATS = KDIM * LDB + 2 * KSTEP * LDA;

__device__ __forceinline__ float gather_a(const float* __restrict__ x, int n, int ho, int wo,
                                          int Wo, int H, int W, int k) {
    if (wo >= Wo) return 0.0f;
    int c = k / 9;
    int r = k - c * 9;
    int kh = r / 3;
    int kw = r - kh * 3;
    size_t idx = ((size_t)(n * CIN + c) * H + (ho + kh)) * W + (wo + kw);
    return x[idx];
}

__global__ void __launch_bounds__(THREADS)
conv_min_tanh_tc_kernel(const float* __restrict__ x,
                        const float* __restrict__ w,
                        const float* __restrict__ bias,
                        float* __restrict__ out,
                        int H, int W, int Ho, int Wo) {
    extern __shared__ __align__(128) float smem[];
    float* Bs = smem;                   // [KDIM][LDB]  tf32 weights, K-major
    float* As = smem + KDIM * LDB;      // [2][KSTEP][LDA] tf32 A tiles, m fastest

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wo_base = blockIdx.x * BM;
    const int n = blockIdx.z;

    // Stage weights once per block: Bs[k][cout] = tf32(w[cout][k]), k = cin*9 + kh*3 + kw
    for (int idx = tid; idx < COUT * KDIM; idx += THREADS) {
        int cout = idx / KDIM;
        int k = idx - cout * KDIM;
        Bs[k * LDB + cout] = wmma::__float_to_tf32(w[idx]);
    }

    float regs[4];

    for (int ho = blockIdx.y; ho < Ho; ho += gridDim.y) {
        // Gather A tile for K-step kk into registers
        auto gather = [&](int kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = tid + i * THREADS;
                int m = e & (BM - 1);
                int kl = e / BM;
                regs[i] = gather_a(x, n, ho, wo_base + m, Wo, H, W, kk * KSTEP + kl);
            }
        };
        // Write registers into shared A buffer (tf32-rounded)
        auto store_a = [&](int buf) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = tid + i * THREADS;
                int m = e & (BM - 1);
                int kl = e / BM;
                As[buf * KSTEP * LDA + kl * LDA + m] = wmma::__float_to_tf32(regs[i]);
            }
        };

        gather(0);
        store_a(0);
        __syncthreads();   // also makes Bs visible on first row

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) wmma::fill_fragment(acc[nt], 0.0f);

        for (int kk = 0; kk < NKSTEP; ++kk) {
            const int buf = kk & 1;
            if (kk + 1 < NKSTEP) gather(kk + 1);   // global loads overlap MMA

            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a_frag;
            wmma::load_matrix_sync(a_frag, As + buf * KSTEP * LDA + warp * 16, LDA);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
                wmma::load_matrix_sync(b_frag, Bs + kk * KSTEP * LDB + nt * 16, LDB);
                wmma::mma_sync(acc[nt], a_frag, b_frag, acc[nt]);
            }

            if (kk + 1 < NKSTEP) store_a(buf ^ 1);
            __syncthreads();
        }

        // Epilogue: bias + channel min + tanh(tanh(.)) per output pixel.
        // Each warp stages 16x16 accumulator tiles through a private scratch
        // region that aliases the (now unused) A buffers.
        float* S = As + warp * 256;             // 16x16, element (m, c) at S[c*16 + m]
        const int m_l  = lane & 15;
        const int half = lane >> 4;
        float runmin = INFINITY;

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::store_matrix_sync(S, acc[nt], 16, wmma::mem_col_major);
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c_l = half * 8 + j;
                float v = S[c_l * 16 + m_l] + bias[nt * 16 + c_l];
                runmin = fminf(runmin, v);
            }
            __syncwarp();
        }
        runmin = fminf(runmin, __shfl_xor_sync(0xffffffffu, runmin, 16));

        if (half == 0) {
            int wo = wo_base + warp * 16 + m_l;
            if (wo < Wo) {
                out[((size_t)n * Ho + ho) * Wo + wo] = tanhf(tanhf(runmin));
            }
        }
        __syncthreads();   // A/scratch buffers are reused by the next row
    }
}

torch::Tensor conv_min_tanh_tc_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == 3 && w.size(3) == 3, "w must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int Ho = H - 2;
    const int Wo = W - 2;
    TORCH_CHECK(Ho > 0 && Wo > 0, "input too small");

    auto out = torch::empty({N, 1, Ho, Wo}, x.options());

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(conv_min_tanh_tc_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    dim3 grid((Wo + BM - 1) / BM, ROW_GROUPS, N);
    dim3 block(THREADS);

    conv_min_tanh_tc_kernel<<<grid, block, smem_bytes,
                              at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), H, W, Ho, Wo);

    return out;
}
"""

conv_tc = load_inline(
    name="conv_min_tanh_tc",
    cpp_sources=conv_tc_cpp,
    cuda_sources=conv_tc_cuda,
    functions=["conv_min_tanh_tc_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (with bias) -> tanh -> tanh.
    The convolution runs as a TF32 Tensor Core implicit GEMM (WMMA). The bias add,
    channel min, and both tanh calls are fused into the same kernel epilogue, so the
    full conv output is never written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_tc.conv_min_tanh_tc_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
