import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune (kept from original setup).
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused implicit-GEMM 3x3 conv (TF32 WMMA tensor cores) + channel-min + bias + double tanh.
#
#   y[n,c,oh,ow]  = sum_{c',kh,kw} x[n,c',oh+kh,ow+kw] * W[c,c',kh,kw]     (no bias)
#   out[n,0,oh,ow] = tanh(tanh(min_c(y[n,c,oh,ow] + bias[c])))
#
# The 254x254x64 conv output never touches DRAM.
#
# Mapping:
#   - Each tile = 32 consecutive output pixels in one row (n, oh), all 64 output channels.
#   - 256 threads = 8 warps; warp w owns accumulator fragment (mt = w&1, nt = w>>1),
#     i.e. 16 pixels x 16 channels. 2 M-tiles x 4 N-tiles = 8 fragments.
#   - GEMM: M = pixels (32), N = out channels (64), K = 9 taps x 16 in-channels = 144,
#     executed as 18 k-steps of 8 (tf32 mma m16n16k8).
#   - Weights Wk[k][oc] (k = (kh*3+kw)*16 + c) are loaded into shared memory once per
#     block; the kernel is persistent (grid ~ 3 blocks per SM) and loops over tiles.
#   - A operand comes directly from the input window in smem (no im2col):
#     Xsm[kh][j][c] with j = column in window, so the A fragment for tap (kh,kw),
#     half h is a row-major 16x8 block at Xsm + kh*34*16 + (mt*16+kw)*16 + h*8, ldm = 16.
#   - Accumulators are staged in Cs[32][64], which aliases the Xsm buffer (never live together).
#   - Epilogue: 8 threads per pixel each reduce 8 channels, combined with shuffles
#     (xor 4,2,1 stay within an aligned group of 8 lanes).

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

#define CIN        16
#define COUT       64
#define KTOT       144          // 9 * CIN
#define TILE_W     32           // output pixels per tile
#define XW         34           // TILE_W + 2 (input columns per tile)
#define NTHREADS   256

__global__ void __launch_bounds__(NTHREADS)
conv3x3_min_tanh2_wmma_kernel(const float* __restrict__ x,      // [N, 16, H, W] NCHW
                              const float* __restrict__ wk,     // [144, 64]
                              const float* __restrict__ bias,   // [64]
                              float* __restrict__ out,          // [N, 1, OH, OW]
                              int H, int W, int OH, int OW,
                              int tiles_per_row, int total_tiles)
{
    __shared__ __align__(256) float Wsm[KTOT * COUT];   // 36864 B, tf32-rounded weights
    __shared__ __align__(256) float buf[TILE_W * COUT]; // 8192 B: Xsm (1632 used) aliased with Cs
    __shared__ __align__(16)  float Bsm[COUT];

    float* Xsm = buf;
    float* Cs  = buf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int mt   = warp & 1;     // pixels mt*16 .. mt*16+15
    const int nt   = warp >> 1;    // channels nt*16 .. nt*16+15

    // Load weights and bias once per block.
    for (int i = tid; i < KTOT * COUT; i += NTHREADS) {
        Wsm[i] = wmma::__float_to_tf32(wk[i]);
    }
    if (tid < COUT) Bsm[tid] = bias[tid];
    __syncthreads();

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int ow0 = (tile % tiles_per_row) * TILE_W;
        const int rest = tile / tiles_per_row;
        const int oh = rest % OH;
        const int n  = rest / OH;

        // Stage input window: rows oh..oh+2, cols ow0..ow0+33, all 16 channels.
        // Xsm layout: [kh][j][c], j = column in window.
        for (int i = tid; i < 3 * XW * CIN; i += NTHREADS) {
            const int j  = i % XW;
            const int t  = i / XW;
            const int c  = t % CIN;
            const int kh = t / CIN;
            const int iw = ow0 + j;
            float v = 0.0f;
            if (iw < W) {
                v = x[(((size_t)n * CIN + c) * H + (oh + kh)) * W + iw];
            }
            Xsm[kh * XW * CIN + j * CIN + c] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::fill_fragment(acc, 0.0f);

        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int kh = tap / 3;
            const int kw = tap % 3;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b;
                const float* aptr = Xsm + kh * XW * CIN + (mt * 16 + kw) * CIN + h * 8;
                const float* bptr = Wsm + (tap * CIN + h * 8) * COUT + nt * 16;
                wmma::load_matrix_sync(a, aptr, CIN);
                wmma::load_matrix_sync(b, bptr, COUT);
                wmma::mma_sync(acc, a, b, acc);
            }
        }

        // All warps must finish reading Xsm before Cs (aliased) is written.
        __syncthreads();
        wmma::store_matrix_sync(Cs + mt * 16 * COUT + nt * 16, acc, COUT, wmma::mem_row_major);
        __syncthreads();

        // Epilogue: 8 threads per pixel, each handles 8 channels.
        const int p   = tid >> 3;      // pixel 0..31
        const int sub = tid & 7;       // channel group
        const float4* cr = reinterpret_cast<const float4*>(Cs + p * COUT + sub * 8);
        const float4 v0 = cr[0];
        const float4 v1 = cr[1];
        const float* bb = Bsm + sub * 8;
        float m = fminf(fminf(fminf(v0.x + bb[0], v0.y + bb[1]),
                              fminf(v0.z + bb[2], v0.w + bb[3])),
                        fminf(fminf(v1.x + bb[4], v1.y + bb[5]),
                              fminf(v1.z + bb[6], v1.w + bb[7])));
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));

        if (sub == 0) {
            const int ow = ow0 + p;
            if (ow < OW) {
                out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
            }
        }
        // Protect Xsm/Cs before the next tile overwrites them.
        __syncthreads();
    }
}

torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor wk, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wk.is_cuda(), "wk must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wk.scalar_type() == torch::kFloat32, "wk must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(), "x must be contiguous 4D NCHW");
    TORCH_CHECK(x.size(1) == 16, "x must have 16 input channels");
    TORCH_CHECK(wk.is_contiguous() && wk.numel() == 144 * 64, "wk must be contiguous [144,64]");
    TORCH_CHECK(bias.is_contiguous() && bias.numel() == 64, "bias must be contiguous [64]");

    const int64_t N = x.size(0);
    const int H = (int)x.size(2);
    const int W = (int)x.size(3);
    const int OH = H - 2;
    const int OW = W - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 conv");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int tiles_per_row = (OW + 31) / 32;
    const int64_t total = N * (int64_t)OH * tiles_per_row;
    if (total == 0) return out;

    int dev = 0;
    cudaGetDevice(&dev);
    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);

    int grid = (int)std::min<int64_t>(total, (int64_t)num_sms * 3);
    if (grid < 1) grid = 1;

    auto stream = at::cuda::getCurrentCUDAStream();
    conv3x3_min_tanh2_wmma_kernel<<<grid, NTHREADS, 0, stream>>>(
        x.data_ptr<float>(),
        wk.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW,
        tiles_per_row, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv3x3_min_bias_tanh2_cuda(torch::Tensor x, torch::Tensor wk, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv3x3_min_tanh2_wmma",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv3x3_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3x3 convolution (16 -> 64 channels, valid padding) implemented as a fused
    TF32 tensor-core implicit GEMM, followed by channel-wise min with bias add
    and double tanh. The convolution output is never materialized in DRAM.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        # Reorder W[oc, c, kh, kw] -> Wk[(kh*3+kw)*16 + c, oc]  (144 x 64, row-major)
        wk = self.conv.weight.permute(2, 3, 1, 0).reshape(144, 64).contiguous()
        bias = self.conv.bias.contiguous()
        return self.fused.conv3x3_min_bias_tanh2_cuda(x, wk, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
