import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64, with bias) + min over channels + tanh + tanh.
# The conv core runs on TF32 tensor cores (WMMA m16n16k8) as an implicit GEMM:
#   M = output pixels (16 per fragment, consecutive x in one row)
#   N = 64 output channels (4 fragments)
#   K = 16 channels x 9 taps = 144 (18 steps of k=8, ordered tap, half, kk)
# Input is staged channel-last in shared memory so A fragments are plain row-major
# loads with ldm = 16. Weights are packed once per block into B-fragment layout.
# Bias is added and the min over the 64 channels is taken in the epilogue, which
# then applies tanh(tanh(.)).
# Each block owns a 2x64 output tile and loops over tiles (persistent grid).

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

using namespace nvcuda;

#define CIN     16
#define KOUT    64
#define TROWS   2                 // output rows per tile
#define TCOLS   64                // output cols per tile
#define IROWS   (TROWS + 2)       // 4 input rows per tile
#define ICOLS   (TCOLS + 2)       // 66 input cols per tile
#define NWARP   4
#define NTHR    (NWARP * 32)
#define SPITCH  68                // scratch row pitch (multiple of 4 for wmma ldm)

#define OFF_IN   0
#define SZ_IN    (IROWS * ICOLS * CIN)        // 4224
#define OFF_W    (OFF_IN + SZ_IN)             // 4224
#define SZ_W     (9 * 2 * 8 * KOUT)           // 9216
#define OFF_B    (OFF_W + SZ_W)               // 13440
#define OFF_SCR  (OFF_B + KOUT)               // 13504
#define SZ_SCR   (NWARP * 16 * SPITCH)        // 4352
#define SMEM_FLOATS (OFF_SCR + SZ_SCR)        // 17856

typedef wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 8, float> FragC;

__global__ void __launch_bounds__(NTHR)
fused_conv_min_tanh_tc_kernel(const float* __restrict__ x,
                              const float* __restrict__ w,
                              const float* __restrict__ bias,
                              float* __restrict__ out,
                              int N, int H, int W, int OH, int OW,
                              int RT, int CT, int total)
{
    extern __shared__ __align__(128) float smem[];
    float* s_in  = smem + OFF_IN;    // [IROWS][ICOLS][CIN], channel-last, tf32-rounded
    float* s_w   = smem + OFF_W;     // [tap][h][kk][KOUT], tf32-rounded
    float* s_b   = smem + OFF_B;     // [KOUT]
    float* s_scr = smem + OFF_SCR;   // [NWARP][16][SPITCH]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Pack weights into B-fragment layout (once per block) ----
    for (int idx = tid; idx < SZ_W; idx += NTHR) {
        int n  = idx % KOUT;
        int t  = idx / KOUT;
        int kk = t % 8;      t /= 8;
        int h  = t % 2;
        int tap = t / 2;
        int ky = tap / 3;
        int kx = tap % 3;
        int c  = h * 8 + kk;
        float v = w[((n * CIN + c) * 3 + ky) * 3 + kx];
        s_w[idx] = wmma::__float_to_tf32(v);
    }
    for (int n = tid; n < KOUT; n += NTHR) s_b[n] = bias[n];
    __syncthreads();

    for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
        const int ct   = tile % CT;
        const int rest = tile / CT;
        const int rt   = rest % RT;
        const int n    = rest / RT;
        const int oy0  = rt * TROWS;
        const int ox0  = ct * TCOLS;

        __syncthreads();   // previous tile's readers are done with s_in

        // ---- Stage input halo (NCHW -> channel-last, zero outside image) ----
        const float* xn = x + (size_t)n * CIN * H * W;
        for (int i = tid; i < SZ_IN; i += NTHR) {
            int ix = i % ICOLS;
            int t  = i / ICOLS;
            int iy = t % IROWS;
            int c  = t / IROWS;
            int gy = oy0 + iy;
            int gx = ox0 + ix;
            float v = 0.f;
            if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
            s_in[(iy * ICOLS + ix) * CIN + c] = wmma::__float_to_tf32(v);
        }
        __syncthreads();

        // ---- Tensor-core implicit GEMM ----
        // Warp w: local output row = w/2, 32 consecutive columns = (w%2)*32 .. +31,
        // processed as two 16-pixel M-tiles (j = 0, 1).
        const int row_local = warp >> 1;
        const int colbase   = (warp & 1) * 32;

        FragC acc[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                wmma::fill_fragment(acc[j][nt], 0.0f);

        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    FragA a0, a1;
                    const float* ap = s_in + ((row_local + ky) * ICOLS + colbase + kx) * CIN + h * 8;
                    wmma::load_matrix_sync(a0, ap, CIN);
                    wmma::load_matrix_sync(a1, ap + 16 * CIN, CIN);

                    const float* bp = s_w + (tap * 2 + h) * 8 * KOUT;
                    FragB b[4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        wmma::load_matrix_sync(b[nt], bp + nt * 16, KOUT);

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        wmma::mma_sync(acc[0][nt], a0, b[nt], acc[0][nt]);
                        wmma::mma_sync(acc[1][nt], a1, b[nt], acc[1][nt]);
                    }
                }
            }
        }

        // ---- Epilogue: bias, min over 64 channels, double tanh ----
        float* scr = s_scr + warp * (16 * SPITCH);
        const int m  = lane >> 1;   // pixel within the 16-pixel M-tile
        const int hf = lane & 1;    // which half of the 64 channels

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                wmma::store_matrix_sync(scr + nt * 16, acc[j][nt], SPITCH, wmma::mem_row_major);
            __syncwarp();

            const float* row = scr + m * SPITCH + hf * 32;
            const float* bb  = s_b + hf * 32;
            float mn = row[0] + bb[0];
            #pragma unroll
            for (int i = 1; i < 32; ++i)
                mn = fminf(mn, row[i] + bb[i]);
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
            __syncwarp();

            if (hf == 0) {
                const int oy = oy0 + row_local;
                const int ox = ox0 + colbase + j * 16 + m;
                if (oy < OH && ox < OW) {
                    out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(mn));
                }
            }
        }
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x,
                                       torch::Tensor weight,
                                       torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN, "x must be [N, 16, H, W]");
    TORCH_CHECK(weight.size(0) == KOUT && weight.size(1) == CIN &&
                weight.size(2) == 3 && weight.size(3) == 3,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.size(0) == KOUT, "bias must be [64]");

    const int N  = x.size(0);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int OH = H - 2;
    const int OW = W - 2;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int RT = (OH + TROWS - 1) / TROWS;
    const int CT = (OW + TCOLS - 1) / TCOLS;
    const int total = N * RT * CT;
    if (total == 0) return out;

    int dev = 0;
    cudaGetDevice(&dev);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = std::min(total, sms * 2);

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(fused_conv_min_tanh_tc_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_tc_kernel<<<grid, NTHR, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, H, W, OH, OW, RT, CT, total);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor weight, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_conv_min_tanh_tc_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh, with the conv core
    executed as a TF32 tensor-core implicit GEMM fused with the epilogue.
    The conv parameters stay in nn.Conv2d so the state dict and init are unchanged.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ext.fused_conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
