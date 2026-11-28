import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (TF32 tensor cores via WMMA, implicit GEMM) + bias
# + channel-min + tanh + tanh. The conv output is never written to global memory.
#
# Tiling: each block handles 4 output rows x 64 output columns of one image.
# 4 warps; warp w owns output columns [16w, 16w+16) and loops over the 4 rows.
# The input halo (6 rows x 66 cols x 16 ch) and the full weight matrix
# (64 out-ch x 144 k, k = (kh*3+kw)*16 + c) are staged once per block in shared
# memory, already converted to TF32.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

constexpr int C_IN    = 16;
constexpr int C_OUT   = 64;
constexpr int K_SZ    = 3;
constexpr int K_TOT   = C_IN * K_SZ * K_SZ;   // 144
constexpr int TILE_R  = 4;                    // output rows per block
constexpr int TILE_C  = 64;                   // output cols per block (4 warps x 16)
constexpr int IN_ROWS = TILE_R + K_SZ - 1;    // 6
constexpr int IN_COLS = TILE_C + K_SZ - 1;    // 66
constexpr int NTHREADS = 128;

__global__ void __launch_bounds__(NTHREADS)
fused_conv_min_tanh2_kernel(const float* __restrict__ x,
                            const float* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            int N, int H, int W) {
    extern __shared__ __align__(128) float smem[];
    float* wsm  = smem;                                   // [C_OUT][K_TOT]  tf32
    float* insm = wsm + C_OUT * K_TOT;                    // [IN_ROWS][IN_COLS][C_IN] tf32
    float* scr  = insm + IN_ROWS * IN_COLS * C_IN;        // [4 warps][16][16]
    float* bsm  = scr + 4 * 256;                          // [C_OUT]

    const int OH = H - K_SZ + 1;
    const int OW = W - K_SZ + 1;
    const int nrt = (OH + TILE_R - 1) / TILE_R;
    const int n   = blockIdx.y / nrt;
    const int rt  = blockIdx.y - n * nrt;
    const int oh0 = rt * TILE_R;
    const int cb  = blockIdx.x * TILE_C;
    const int tid = threadIdx.x;

    // ---- stage weights: src w[oc][c][pos] (coalesced), dst wsm[oc][pos*16 + c] ----
    for (int s = tid; s < C_OUT * K_TOT; s += NTHREADS) {
        int oc  = s / K_TOT;
        int rem = s - oc * K_TOT;
        int c   = rem / (K_SZ * K_SZ);
        int pos = rem - c * (K_SZ * K_SZ);
        wsm[oc * K_TOT + pos * C_IN + c] = nvcuda::wmma::__float_to_tf32(w[s]);
    }
    if (tid < C_OUT) bsm[tid] = bias[tid];

    // ---- stage input halo: NCHW global -> [row][col][c] smem, tf32 ----
    const float* xn = x + (size_t)n * C_IN * H * W;
    for (int idx = tid; idx < IN_ROWS * C_IN * IN_COLS; idx += NTHREADS) {
        int col = idx % IN_COLS;
        int tc  = idx / IN_COLS;
        int c   = tc % C_IN;
        int t   = tc / C_IN;
        int rin = oh0 + t;
        int gc  = cb + col;
        float v = 0.f;
        if (rin < H && gc < W) v = xn[((size_t)c * H + rin) * W + gc];
        insm[(t * IN_COLS + col) * C_IN + c] = nvcuda::wmma::__float_to_tf32(v);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wc0  = warp * 16;          // local input/output column base of this warp
    const int p    = lane >> 1;          // pixel within the 16-pixel M tile
    const int h    = lane & 1;           // which half of the 16 channels this lane covers
    float* sc = scr + warp * 256;

    for (int r = 0; r < TILE_R; ++r) {
        const int oh = oh0 + r;
        if (oh >= OH) break;             // uniform across the block

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) nvcuda::wmma::fill_fragment(acc[j], 0.0f);

        #pragma unroll
        for (int kh = 0; kh < K_SZ; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < K_SZ; ++kw) {
                #pragma unroll
                for (int cs = 0; cs < 2; ++cs) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
                                           nvcuda::wmma::precision::tf32,
                                           nvcuda::wmma::row_major> a_frag;
                    nvcuda::wmma::load_matrix_sync(
                        a_frag, insm + ((r + kh) * IN_COLS + wc0 + kw) * C_IN + cs * 8, C_IN);

                    const int kidx = (kh * K_SZ + kw) * C_IN + cs * 8;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
                                               nvcuda::wmma::precision::tf32,
                                               nvcuda::wmma::col_major> b_frag;
                        nvcuda::wmma::load_matrix_sync(
                            b_frag, wsm + j * 16 * K_TOT + kidx, K_TOT);
                        nvcuda::wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
                    }
                }
            }
        }

        // ---- epilogue: + bias, min over channels, tanh, tanh ----
        float mval = INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            nvcuda::wmma::store_matrix_sync(sc, acc[j], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int oc = j * 16 + h * 8 + i;
                mval = fminf(mval, sc[p * 16 + h * 8 + i] + bsm[oc]);
            }
            __syncwarp();
        }
        mval = fminf(mval, __shfl_xor_sync(0xffffffffu, mval, 1));

        if (h == 0) {
            const int ow = cb + wc0 + p;
            if (ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(mval));
            }
        }
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "fused_conv_min_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "fused_conv_min_tanh2: weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_conv_min_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "fused_conv_min_tanh2: x must be contiguous (NCHW)");
    TORCH_CHECK(weight.is_contiguous(), "fused_conv_min_tanh2: weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_conv_min_tanh2: bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == C_IN, "fused_conv_min_tanh2: x must be [N,16,H,W]");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == C_OUT && weight.size(1) == C_IN &&
                weight.size(2) == K_SZ && weight.size(3) == K_SZ,
                "fused_conv_min_tanh2: weight must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == C_OUT, "fused_conv_min_tanh2: bias must have 64 elements");

    const int N  = (int)x.size(0);
    const int H  = (int)x.size(2);
    const int W  = (int)x.size(3);
    const int OH = H - K_SZ + 1;
    const int OW = W - K_SZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "fused_conv_min_tanh2: input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N == 0) return out;

    const int nrt = (OH + TILE_R - 1) / TILE_R;
    dim3 grid((OW + TILE_C - 1) / TILE_C, nrt * N);
    dim3 block(NTHREADS);
    const size_t smem_bytes =
        (size_t)(C_OUT * K_TOT + IN_ROWS * IN_COLS * C_IN + 4 * 256 + C_OUT) * sizeof(float);

    cudaFuncSetAttribute(fused_conv_min_tanh2_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh2_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, H, W);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_tf32",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Fused 3x3 valid convolution (implicit GEMM on TF32 tensor cores) with bias,
    channel-wise min, and double tanh. The conv output is never materialized.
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
