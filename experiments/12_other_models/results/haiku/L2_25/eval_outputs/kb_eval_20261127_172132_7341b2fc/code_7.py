import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# CUDA sources: TF32 wmma implicit-GEMM 3x3 convolution (16 -> 64 channels)
# followed by the fused bias + channel-min + tanh(tanh(.)) epilogue.
# ---------------------------------------------------------------------------
conv_epilogue_cpp = r"""
#include <torch/extension.h>
torch::Tensor conv3x3_tf32_cuda(torch::Tensor x, torch::Tensor wt);
torch::Tensor fused_min_tanh_cuda(torch::Tensor y, torch::Tensor bias);
"""

conv_epilogue_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define MAX_C 1024

// ---------------------------------------------------------------------------
// Convolution geometry (specialized): Cin = 16, Cout = 64, kernel 3x3, stride 1,
// no padding. Implicit GEMM: M = pixels, N = 64 couts, K = 9 taps * 16 cin = 144.
// ---------------------------------------------------------------------------
#define CONV_CIN          16
#define CONV_COUT         64
#define CONV_K            144                    // 9 * 16
#define CONV_BLOCK_COLS   64                     // output columns per block
#define CONV_THREADS      128                    // 4 warps, 16 pixels each
#define IN_ROWS           3                      // kh rows of halo
#define IN_COLS           66                     // 64 + kw halo (2)
#define WT_SMEM_FLOATS    (CONV_K * CONV_COUT)           // 9216
#define IN_SMEM_FLOATS    (IN_ROWS * IN_COLS * CONV_CIN) // 3168
#define OUT_PITCH         68                     // padded pixel pitch for output tile

typedef wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 8, float> FragC;

// Block = one output row (n, oh) x 64 consecutive output columns.
// Warp w owns output pixels [16w, 16w+16) and all 64 output channels.
__global__ void __launch_bounds__(CONV_THREADS)
conv3x3_tf32_kernel(const float* __restrict__ x,
                    const float* __restrict__ wt,
                    float* __restrict__ y,
                    int N, int H, int W) {
    extern __shared__ __align__(128) float smem[];
    float* s_wt = smem;                    // [144][64] tf32; reused as output tile later
    float* s_in = smem + WT_SMEM_FLOATS;   // [3][66][16] tf32 (pixel-major, cin contiguous)

    const int OH = H - 2;
    const int OW = W - 2;
    const int n   = blockIdx.x / OH;
    const int oh  = blockIdx.x - n * OH;
    const int ow0 = blockIdx.y * CONV_BLOCK_COLS;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    // Stage weights (already [tap*16+cin][cout] layout) as TF32.
    for (int i = tid; i < WT_SMEM_FLOATS; i += CONV_THREADS) {
        s_wt[i] = wmma::__float_to_tf32(wt[i]);
    }

    // Stage input halo: rows oh..oh+2, cols ow0..ow0+65, all 16 channels.
    // Columns >= W are zero-filled (only affects masked output pixels).
    for (int i = tid; i < IN_SMEM_FLOATS; i += CONV_THREADS) {
        const int col  = i % IN_COLS;
        const int rest = i / IN_COLS;
        const int kh  = rest % IN_ROWS;
        const int cin = rest / IN_ROWS;
        const int gw  = ow0 + col;
        float v = 0.0f;
        if (gw < W) {
            v = x[(((size_t)n * CONV_CIN + cin) * H + (oh + kh)) * W + gw];
        }
        s_in[(kh * IN_COLS + col) * CONV_CIN + cin] = wmma::__float_to_tf32(v);
    }
    __syncthreads();

    FragC acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::fill_fragment(acc[j], 0.0f);
    }

    // K loop: 9 taps x 2 halves of 8 input channels = 18 steps of K=8.
    #pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
        const int kh = tap / 3;
        const int kw = tap - kh * 3;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            FragA a;
            // A(i, k) = in[kh][16*warp + i + kw][half*8 + k]; row stride = 16 floats.
            const float* a_ptr = s_in + (kh * IN_COLS + warp * 16 + kw) * CONV_CIN + half * 8;
            wmma::load_matrix_sync(a, a_ptr, CONV_CIN);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                FragB b;
                // B(k, c) = Wt[tap*16 + half*8 + k][16*j + c]; row stride = 64 floats.
                const float* b_ptr = s_wt + (tap * CONV_CIN + half * 8) * CONV_COUT + j * 16;
                wmma::load_matrix_sync(b, b_ptr, CONV_COUT);
                wmma::mma_sync(acc[j], a, b, acc[j]);
            }
        }
    }

    // Reuse the weight region as the output tile: s_out[cout][pixel], pitch 68.
    __syncthreads();
    float* s_out = s_wt;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // element (pixel i, cout c) at s_out[(16*j + c)*68 + 16*warp + i]
        wmma::store_matrix_sync(s_out + (j * 16) * OUT_PITCH + warp * 16,
                                acc[j], OUT_PITCH, wmma::mem_col_major);
    }
    __syncthreads();

    // Coalesced NCHW write-back, masking columns >= OW.
    for (int idx = tid; idx < CONV_COUT * CONV_BLOCK_COLS; idx += CONV_THREADS) {
        const int co  = idx >> 6;
        const int pix = idx & 63;
        const int ow  = ow0 + pix;
        if (ow < OW) {
            y[(((size_t)n * CONV_COUT + co) * OH + oh) * OW + ow] =
                s_out[co * OUT_PITCH + pix];
        }
    }
}

torch::Tensor conv3x3_tf32_cuda(torch::Tensor x, torch::Tensor wt) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wt.is_cuda(), "wt must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wt.scalar_type() == torch::kFloat32, "wt must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N, C, H, W]");
    TORCH_CHECK(x.size(1) == CONV_CIN, "x must have 16 input channels");
    TORCH_CHECK(wt.numel() == CONV_K * CONV_COUT, "wt must have 144*64 elements");

    x = x.contiguous();
    wt = wt.contiguous();

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - 2;
    const int OW = W - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 convolution");

    auto y = torch::empty({N, CONV_COUT, OH, OW}, x.options());

    const size_t smem_bytes = (size_t)(WT_SMEM_FLOATS + IN_SMEM_FLOATS) * sizeof(float);
    cudaFuncSetAttribute(conv3x3_tf32_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    dim3 grid(N * OH, (OW + CONV_BLOCK_COLS - 1) / CONV_BLOCK_COLS);
    dim3 block(CONV_THREADS);

    conv3x3_tf32_kernel<<<grid, block, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), wt.data_ptr<float>(), y.data_ptr<float>(), N, H, W);

    return y;
}

// ---------------------------------------------------------------------------
// Fused epilogue: out[n,0,h,w] = tanh(tanh(min_c (y[n,c,h,w] + bias[c])))
// ---------------------------------------------------------------------------
__global__ void fused_bias_min_tanh_kernel(
        const float* __restrict__ y,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int C, int HW, long long total_pix) {

    __shared__ float s_bias[MAX_C];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        s_bias[i] = bias[i];
    }
    __syncthreads();

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pix) return;

    long long n = idx / HW;
    long long p = idx - n * HW;
    const float* base = y + n * (long long)C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        float v = base[(long long)c * HW] + s_bias[c];
        m = fminf(m, v);
    }

    // tanh is monotonic, so min commutes with it; apply once per pixel.
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be 4D [N, C, H, W]");

    y = y.contiguous();
    bias = bias.contiguous();

    const int64_t N = y.size(0), C = y.size(1), H = y.size(2), W = y.size(3);
    TORCH_CHECK(C <= MAX_C, "C exceeds MAX_C for shared-memory bias staging");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");

    const int64_t HW = H * W;
    auto out = torch::empty({N, 1, H, W}, y.options());

    const long long total = (long long)(N * HW);
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);

    fused_bias_min_tanh_kernel<<<blocks, threads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        (int)C, (int)HW, total);

    return out;
}
"""

conv_epilogue = load_inline(
    name="conv_tf32_fused_epilogue",
    cpp_sources=conv_epilogue_cpp,
    cuda_sources=conv_epilogue_cuda,
    functions=["conv3x3_tf32_cuda", "fused_min_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d (16 -> 64, 3x3, no bias in conv) implemented as a TF32 tensor-core
    implicit GEMM, followed by the fused bias + channel-min + tanh(tanh(.)) kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # [Cout, Cin, kh, kw] -> [kh, kw, Cin, Cout] -> [144, 64], row = tap*16 + cin
        out_c = self.conv.out_channels
        wt = self.conv.weight.permute(2, 3, 1, 0).reshape(-1, out_c).contiguous()
        y = conv_epilogue.conv3x3_tf32_cuda(x, wt)
        return conv_epilogue.fused_min_tanh_cuda(y, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
