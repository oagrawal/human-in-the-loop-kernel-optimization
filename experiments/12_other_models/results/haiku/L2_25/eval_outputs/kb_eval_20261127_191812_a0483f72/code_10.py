import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused 3x3 convolution (implicit GEMM on TF32 tensor cores via WMMA) with the
# channel-wise min, bias add and double tanh epilogue. The 64-channel conv output
# is never written to global memory.
#
#   out[n,0,h,w] = tanh(tanh(min_c(conv(x)[n,c,h,w] + bias[c])))
#
# Work decomposition:
#   * One tile = one output row (64 consecutive pixels) of one image.
#   * 128 threads = 4 warps; warp w owns output pixels [16w, 16w+16) x all 64 channels
#     (four 16x16 accumulator fragments).
#   * Input halo (3 rows x 66 cols x 16 ch, NHWC) staged in shared memory.
#   * Weights re-laid out to [kh*3+kw][cin][cout] and kept resident in shared memory.
#   * K = 9*16 = 144 processed as 18 steps of k=8 (one (kh,kw) position x 8 channels).
#   * Epilogue: accumulators stored to a 64x64 smem buffer (col-major, [cout][pixel]),
#     then one thread per pixel computes the channel min and the double tanh.
#   * Persistent grid-stride loop over tiles.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

namespace {
constexpr int CIN = 16;
constexpr int COUT = 64;
constexpr int KSZ = 3;
constexpr int TILE_W = 64;
constexpr int HALO_W = TILE_W + KSZ - 1;          // 66
constexpr int HALO_ROWS = KSZ;                    // 3
constexpr int SX_FLOATS = HALO_ROWS * HALO_W * CIN;   // 3168
constexpr int SW_FLOATS = KSZ * KSZ * CIN * COUT;     // 9216
constexpr int SACC_FLOATS = COUT * TILE_W;            // 4096
constexpr int SMEM_FLOATS = SX_FLOATS + SW_FLOATS + SACC_FLOATS;
constexpr int THREADS = 128;
}  // namespace

__global__ void __launch_bounds__(THREADS)
conv3x3_min_bias_tanh2_kernel(const float* __restrict__ x,     // NHWC [N,H,W,16]
                              const float* __restrict__ wt,    // [9][16][64]
                              const float* __restrict__ bias,  // [64]
                              float* __restrict__ out,         // [N,1,OH,OW]
                              int N, int H, int W, int OH, int OW,
                              int numTiles) {
    extern __shared__ __align__(128) float smem[];
    float* sx = smem;                    // halo   [3][66][16]
    float* sw = smem + SX_FLOATS;        // weight [9][16][64]
    float* sacc = sw + SW_FLOATS;        // acc    [64 cout][64 pixel]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int tilesPerRow = (OW + TILE_W - 1) / TILE_W;

    // Load weights once per block (resident for all tiles).
    {
        const float4* src = reinterpret_cast<const float4*>(wt);
        float4* dst = reinterpret_cast<float4*>(sw);
        for (int i = tid; i < SW_FLOATS / 4; i += THREADS) dst[i] = src[i];
    }

    for (int tile = blockIdx.x; tile < numTiles; tile += gridDim.x) {
        const int n = tile / (OH * tilesPerRow);
        const int rem = tile - n * (OH * tilesPerRow);
        const int h = rem / tilesPerRow;
        const int w0 = (rem - h * tilesPerRow) * TILE_W;

        __syncthreads();  // previous tile's epilogue finished reading sacc

        // Stage the halo: 3 rows x 66 cols x 16 channels, as float4 vectors.
        for (int i = tid; i < HALO_ROWS * HALO_W * (CIN / 4); i += THREADS) {
            const int r = i / (HALO_W * 4);
            const int rem2 = i - r * (HALO_W * 4);
            const int col = rem2 >> 2;
            const int q = rem2 & 3;
            const int iw = w0 + col;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (iw < W) {
                const float* src =
                    x + ((((size_t)n * H + (h + r)) * W + iw) * CIN) + q * 4;
                v = *reinterpret_cast<const float4*>(src);
            }
            *reinterpret_cast<float4*>(sx + (r * HALO_W + col) * CIN + q * 4) = v;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

        // Implicit GEMM mainloop: 18 K-steps of 8 (9 positions x 2 channel halves).
        for (int s = 0; s < 18; ++s) {
            const int pos = s >> 1;
            const int c0 = (s & 1) * 8;
            const int kh = pos / KSZ;
            const int kw = pos - kh * KSZ;

            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                           wmma::row_major> a;
            wmma::load_matrix_sync(a, sx + (kh * HALO_W + warp * 16 + kw) * CIN + c0, CIN);
#pragma unroll
            for (int t = 0; t < a.num_elements; ++t)
                a.x[t] = wmma::__float_to_tf32(a.x[t]);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                               wmma::row_major> b;
                wmma::load_matrix_sync(b, sw + (pos * CIN + c0) * COUT + j * 16, COUT);
#pragma unroll
                for (int t = 0; t < b.num_elements; ++t)
                    b.x[t] = wmma::__float_to_tf32(b.x[t]);
                wmma::mma_sync(acc[j], a, b, acc[j]);
            }
        }

        // Store accumulators to smem as [cout][pixel].
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(sacc + warp * 16 + j * 16 * COUT, acc[j], TILE_W,
                                    wmma::mem_col_major);
        }
        __syncthreads();

        // Epilogue: one thread per pixel, min over channels of (acc + bias), double tanh.
        if (tid < TILE_W) {
            float m = INFINITY;
#pragma unroll 8
            for (int c = 0; c < COUT; ++c) {
                m = fminf(m, sacc[c * TILE_W + tid] + __ldg(bias + c));
            }
            const int w = w0 + tid;
            if (w < OW) {
                out[((size_t)n * OH + h) * OW + w] = tanhf(tanhf(m));
            }
        }
    }
}

torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor wt,
                                          torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wt.is_cuda(), "wt must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wt.scalar_type() == torch::kFloat32, "wt must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.size(1) == CIN, "x must have 16 input channels");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "x must be channels_last (NHWC) contiguous");
    TORCH_CHECK(wt.is_contiguous() && wt.numel() == KSZ * KSZ * CIN * COUT,
                "wt must be contiguous with 9*16*64 elements");
    TORCH_CHECK(bias.is_contiguous() && bias.numel() == COUT,
                "bias must be contiguous with 64 elements");

    const int N = (int)x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - KSZ + 1;
    const int OW = W - KSZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 convolution");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    const int64_t numTiles64 = (int64_t)N * OH * ((OW + TILE_W - 1) / TILE_W);
    if (numTiles64 == 0) return out;
    const int numTiles = (int)numTiles64;

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    auto kernel = conv3x3_min_bias_tanh2_kernel;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    int dev = 0;
    cudaGetDevice(&dev);
    int numSMs = 0;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    int blocksPerSM = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, kernel, THREADS,
                                                  smem_bytes);
    if (blocksPerSM < 1) blocksPerSM = 1;
    int grid = blocksPerSM * numSMs;
    if (grid > numTiles) grid = numTiles;

    auto stream = at::cuda::getCurrentCUDAStream();
    kernel<<<grid, THREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(), wt.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, H, W, OH, OW, numTiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor wt, "
    "torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv3x3_min_bias_tanh2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv3x3_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3x3 convolution fused with channel-wise min, bias add and double tanh.
    The convolution is computed as an implicit GEMM on TF32 tensor cores inside a
    custom kernel; the full conv intermediate is never written to global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        assert in_channels == 16 and out_channels == 64 and kernel_size == 3, \
            "fused kernel is specialized for C_in=16, C_out=64, k=3"
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        # [cout, cin, kh, kw] -> [kh*3+kw, cin, cout]
        wt = self.conv.weight.permute(2, 3, 1, 0).reshape(9, 16, 64).contiguous()
        bias = self.conv.bias.contiguous()
        return self.fused.conv3x3_min_bias_tanh2_cuda(x, wt, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
