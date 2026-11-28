import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

fused_conv_cpp = r"""
#include <torch/extension.h>
torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

fused_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

// Fixed problem configuration: Conv2d(16 -> 64, k=3, valid), then min over channels
// of (conv + bias), followed by tanh(tanh(.)).
#define C_IN      16
#define C_OUT     64
#define KSZ       3
#define KTOT      144          // C_IN * KSZ * KSZ
#define TILE_P    64           // output pixels (along W) per block
#define XPATCH    66           // TILE_P + KSZ - 1 input columns per block
#define LDK       148          // padded leading dim for weight / im2col tiles (multiple of 4)
#define LDC       68           // padded leading dim for accumulator tile
#define NTHREADS  256          // 8 warps

// Shared memory layout (in floats)
#define OFF_X     0                       // s_x  [16][3][66]      = 3168 floats
#define OFF_W     3200                    // s_w  [64][148]        = 9472 floats
#define OFF_A     12672                   // s_a  [64][148]        = 9472 floats
                                          // s_acc [64][68] aliases s_a (4352 floats)
                                          // s_part aliases s_x (256 floats)
#define SMEM_FLOATS 22144
#define SMEM_BYTES  (SMEM_FLOATS * 4)

typedef wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> FragB;
typedef wmma::fragment<wmma::accumulator, 16, 16, 8, float> FragC;

__global__ void __launch_bounds__(NTHREADS)
fused_conv_min_tanh_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int N, int H, int W, int OH, int OW, int nstrips)
{
    extern __shared__ __align__(128) float smem[];
    float* s_x    = smem + OFF_X;
    float* s_w    = smem + OFF_W;
    float* s_a    = smem + OFF_A;
    float* s_acc  = smem + OFF_A;
    float* s_part = smem + OFF_X;

    const int tid = threadIdx.x;

    // Block -> (n, oh, strip)
    const int b     = blockIdx.x;
    const int strip = b % nstrips;
    const int t     = b / nstrips;
    const int oh    = t % OH;
    const int n     = t / OH;
    const int ow0   = strip * TILE_P;

    // 1) Input patch: rows oh..oh+2, cols ow0..ow0+65, all 16 channels.
    //    Columns >= W are zero-filled (only affects masked outputs).
    for (int i = tid; i < C_IN * KSZ * XPATCH; i += NTHREADS) {
        const int col = i % XPATCH;
        const int r   = (i / XPATCH) % KSZ;
        const int ci  = i / (XPATCH * KSZ);
        const int gc  = ow0 + col;
        float v = 0.f;
        if (gc < W) {
            v = x[(((size_t)n * C_IN + ci) * H + (oh + r)) * W + gc];
        }
        s_x[i] = v;
    }

    // 2) Weights [64][144] -> s_w[co][k] with TF32 rounding.
    for (int i = tid; i < C_OUT * KTOT; i += NTHREADS) {
        const int co = i / KTOT;
        const int k  = i - co * KTOT;
        s_w[co * LDK + k] = wmma::__float_to_tf32(w[i]);
    }
    __syncthreads();

    // 3) Im2col A tile: s_a[p][ci*9 + kh*3 + kw] = s_x[ci][kh][p + kw]
    for (int i = tid; i < TILE_P * KTOT; i += NTHREADS) {
        const int p  = i / KTOT;
        const int k  = i - p * KTOT;
        const int ci = k / 9;
        const int rr = k - ci * 9;
        const int kh = rr / 3;
        const int kw = rr - kh * 3;
        s_a[p * LDK + k] = wmma::__float_to_tf32(s_x[ci * KSZ * XPATCH + kh * XPATCH + p + kw]);
    }
    __syncthreads();

    // 4) Tensor-core GEMM: [64 px x 144] * [144 x 64 co].
    //    Warp -> (16-pixel m-tile mt, 32-channel half nh).
    const int warp = tid >> 5;
    const int mt   = warp & 3;
    const int nh   = warp >> 2;

    FragC acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    const float* a_ptr  = s_a + mt * 16 * LDK;
    const float* b_ptr0 = s_w + (nh * 32) * LDK;
    const float* b_ptr1 = b_ptr0 + 16 * LDK;

    #pragma unroll 2
    for (int ks = 0; ks < KTOT / 8; ++ks) {
        FragA a;
        FragB b0, b1;
        wmma::load_matrix_sync(a,  a_ptr  + ks * 8, LDK);
        wmma::load_matrix_sync(b0, b_ptr0 + ks * 8, LDK);
        wmma::load_matrix_sync(b1, b_ptr1 + ks * 8, LDK);
        wmma::mma_sync(acc0, a, b0, acc0);
        wmma::mma_sync(acc1, a, b1, acc1);
    }
    __syncthreads();   // s_a is about to be aliased by s_acc

    // 5) Store accumulators to s_acc[co][p] (col-major fragment store).
    wmma::store_matrix_sync(s_acc + (nh * 32)      * LDC + mt * 16, acc0, LDC, wmma::mem_col_major);
    wmma::store_matrix_sync(s_acc + (nh * 32 + 16) * LDC + mt * 16, acc1, LDC, wmma::mem_col_major);
    __syncthreads();

    // 6) Epilogue: 256 threads = 64 pixels x 4 channel quarters.
    //    Partial min over 16 channels with bias, combine via s_part.
    const int p = tid & 63;
    const int q = tid >> 6;
    float mn = INFINITY;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int co = q * 16 + c;
        mn = fminf(mn, s_acc[co * LDC + p] + bias[co]);
    }
    s_part[q * 64 + p] = mn;
    __syncthreads();

    if (tid < 64) {
        const float m = fminf(fminf(s_part[p], s_part[64 + p]),
                              fminf(s_part[128 + p], s_part[192 + p]));
        const int ow = ow0 + p;
        if (ow < OW) {
            // tanh is monotonic, so min commutes with it.
            out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
        }
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    TORCH_CHECK(x.dim() == 4 && x.size(1) == C_IN, "x must be [N, 16, H, W]");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == C_OUT && weight.size(1) == C_IN &&
                weight.size(2) == KSZ && weight.size(3) == KSZ,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == C_OUT, "bias must have 64 elements");

    const int N  = (int)x.size(0);
    const int H  = (int)x.size(2);
    const int W  = (int)x.size(3);
    const int OH = H - KSZ + 1;
    const int OW = W - KSZ + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small");

    const int nstrips = (OW + TILE_P - 1) / TILE_P;
    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int64_t blocks64 = (int64_t)N * OH * nstrips;
    const unsigned int blocks = (unsigned int)blocks64;

    C10_CUDA_CHECK(cudaFuncSetAttribute(fused_conv_min_tanh_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        SMEM_BYTES));

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_kernel<<<blocks, NTHREADS, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, H, W, OH, OW, nstrips);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
    Conv2d(16 -> 64, k=3) -> min over channels (with bias) -> tanh -> tanh.
    The convolution (implicit GEMM on TF32 tensor cores), bias add, channel min,
    and both tanh calls are fused into one custom CUDA kernel that writes only
    the [N, 1, H-2, W-2] result.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()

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
