```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: valid 3x3 convolution (16 -> 64 channels, TF32 WMMA implicit GEMM),
# followed by per-pixel min over output channels of (conv[c] + bias[c]) and tanh(tanh(.)).
# The [N,64,H,W] conv intermediate never touches global memory.
#
# Mapping:
#   GEMM M = 64 output pixels per tile (one output row segment), N = 64 channels, K = 9*16.
#   A (im2col-like) operand: sA[kw][ci][kh][px] in shared memory, so each (kh,kw,ci-step)
#   fragment is a plain strided, 32B-aligned pointer (ldm = 192).
#   B (weights) operand: sW[kpos][c][ci] in shared memory (ldm = 16).
#   4 warps, each owning 16 pixels x 64 channels (4 accumulator fragments).
# Epilogue: accumulators are stored to shared memory (overlaying sA), then each thread
# reduces 32 channels for one pixel, the two halves are combined, and tanh(tanh) is applied.
# The kernel is persistent: each block loads the weights once and loops over tiles.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <algorithm>

using namespace nvcuda;

constexpr int CIN = 16;
constexpr int COUT = 64;
constexpr int KS = 3;
constexpr int TILE_PX = 64;
constexpr int NTHREADS = 128;
constexpr int SW_FLOATS = KS * KS * COUT * CIN;   // 9216
constexpr int SA_FLOATS = KS * CIN * KS * TILE_PX; // 9216
constexpr int LDE = 68;                            // padded leading dim for epilogue
constexpr int SMEM_BYTES = (SW_FLOATS + SA_FLOATS + COUT + COUT) * 4; // 74240

__global__ void __launch_bounds__(NTHREADS)
fused_conv3x3_min_tanh2_kernel(const float* __restrict__ x,
                               const float* __restrict__ W,
                               const float* __restrict__ bias,
                               float* __restrict__ out,
                               int N, int H, int Wd, int OH, int OW,
                               int TPR, int total_tiles)
{
    extern __shared__ __align__(128) unsigned char smem_raw[];
    float* sW    = reinterpret_cast<float*>(smem_raw);
    float* sA    = sW + SW_FLOATS;
    float* sBias = sA + SA_FLOATS;
    float* sMin  = sBias + COUT;
    float* sE    = sA;   // epilogue overlay on sA (after MMA is finished)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    // Load weights once per block, permuted to [kpos][c][ci] with kpos = kh*3 + kw.
    // Original layout: W[c][ci][kh][kw] -> flat g = (c*16+ci)*9 + kh*3 + kw.
    for (int g = tid; g < COUT * CIN * KS * KS; g += NTHREADS) {
        int kpos = g % 9;
        int cc = g / 9;              // c*16 + ci
        sW[kpos * (COUT * CIN) + cc] = W[g];
    }
    for (int c = tid; c < COUT; c += NTHREADS) sBias[c] = bias[c];

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int n = tile / (OH * TPR);
        const int rem = tile - n * (OH * TPR);
        const int oh = rem / TPR;
        const int ow0 = (rem - oh * TPR) * TILE_PX;

        // Fill sA[kw][ci][kh][px] = x[n, ci, oh+kh, ow0+px+kw]  (0 beyond input width)
        #pragma unroll 8
        for (int idx = tid; idx < SA_FLOATS; idx += NTHREADS) {
            int px = idx & 63;
            int t = idx >> 6;
            int kh = t % 3;
            t /= 3;
            int ci = t & 15;
            int kw = t >> 4;
            int iw = ow0 + px + kw;
            float v = 0.f;
            if (iw < Wd) {
                v = x[(((size_t)n * CIN + ci) * H + (oh + kh)) * Wd + iw];
            }
            sA[idx] = v;
        }
        __syncthreads();

        // Implicit GEMM with TF32 WMMA (m16n16k8)
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

        #pragma unroll
        for (int kh = 0; kh < KS; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < KS; ++kw) {
                const int kpos = kh * KS + kw;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> a;
                    const float* aptr = sA + (kw * CIN + 8 * s) * (KS * TILE_PX) + kh * TILE_PX + warp * 16;
                    wmma::load_matrix_sync(a, aptr, KS * TILE_PX);
                    #pragma unroll
                    for (int e = 0; e < a.num_elements; ++e) a.x[e] = wmma::__float_to_tf32(a.x[e]);

                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b;
                        const float* bptr = sW + kpos * (COUT * CIN) + j * 16 * CIN + 8 * s;
                        wmma::load_matrix_sync(b, bptr, CIN);
                        #pragma unroll
                        for (int e = 0; e < b.num_elements; ++e) b.x[e] = wmma::__float_to_tf32(b.x[e]);
                        wmma::mma_sync(acc[j], a, b, acc[j]);
                    }
                }
            }
        }

        __syncthreads();  // all reads of sA finished before overlaying sE

        // Store accumulators: element (px, c) at sE[px + c*LDE]
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(sE + warp * 16 + j * 16 * LDE, acc[j], LDE, wmma::mem_col_major);
        }
        __syncthreads();

        // Epilogue: thread (p, h) reduces channels [h*32, h*32+32) for pixel p
        {
            const int p = tid & 63;
            const int h = tid >> 6;
            float pm = INFINITY;
            #pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                int c = h * 32 + i;
                pm = fminf(pm, sE[c * LDE + p] + sBias[c]);
            }
            if (h == 1) sMin[p] = pm;
            __syncthreads();
            if (h == 0) {
                float m = fminf(pm, sMin[p]);
                float r = tanhf(tanhf(m));
                int ow = ow0 + p;
                if (ow < OW) {
                    out[((size_t)n * OH + oh) * OW + ow] = r;
                }
            }
        }
    }
}

torch::Tensor fused_conv3x3_min_tanh2_cuda(torch::Tensor x, torch::Tensor W, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(W.is_cuda(), "W must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(W.scalar_type() == torch::kFloat32, "W must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(W.is_contiguous(), "W must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == 16, "x must be [N,16,H,W]");
    TORCH_CHECK(W.dim() == 4 && W.size(0) == 64 && W.size(1) == 16 && W.size(2) == 3 && W.size(3) == 3,
                "W must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == 64, "bias must have 64 elements");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int Wd = (int)x.size(3);
    const int OH = H - 2;
    const int OW = Wd - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int TPR = (OW + TILE_PX - 1) / TILE_PX;
    const int total_tiles = N * OH * TPR;
    if (total_tiles == 0) return out;

    const int dev = x.get_device();
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

    auto kernel = fused_conv3x3_min_tanh2_kernel;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    const int blocks_per_sm = 2;
    int grid = std::min<int>(total_tiles, sms * blocks_per_sm);
    if (grid < 1) grid = 1;

    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        W.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, H, Wd, OH, OW, TPR, total_tiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv3x3_min_tanh2_cuda(torch::Tensor x, torch::Tensor W, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv3x3_min_tanh2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv3x3_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Valid 3x3 convolution (16 -> 64 channels) fused with a channel-wise min of
    (conv[c] + bias[c]) and tanh(tanh(.)). The convolution runs as a TF32 WMMA implicit
    GEMM inside a custom CUDA kernel, so the [N,64,H,W] intermediate is never written
    to global memory. Only the [N,1,H,W] result is produced.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Used only as a parameter container for weight and bias.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.fused_conv3x3_min_tanh2_cuda(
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
    return [torch.rand(batch_size, in_channels, height, width).cuda