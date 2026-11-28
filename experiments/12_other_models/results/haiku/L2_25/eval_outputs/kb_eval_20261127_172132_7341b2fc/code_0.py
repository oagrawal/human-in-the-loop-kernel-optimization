import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh, executed as an implicit GEMM on TF32 tensor cores.
#
#   M = output pixels, N = 64 output channels, K = 16*3*3 = 144 (18 k-steps of 8)
#
# Block tile: 8 output rows x 32 output columns for one image, 256 threads (8 warps).
# Warp w owns output row oy0 + w: two m16 tiles (32 pixels) x eight n8 tiles (64 channels)
# -> 16 mma per k-step, 64 FP32 accumulators per thread.
# The 16x10x34 input halo (TF32-rounded) and the 144x64 weight matrix (TF32-rounded,
# padded to stride 72 for conflict-free B-fragment loads) are staged once per block in
# shared memory. The channel min is taken in registers, reduced across the quad that
# shares a pixel row with two __shfl_xor_sync steps, and only the 64-channel minimum
# is written out after tanh(tanh(.)).

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define CIN     16
#define KOUT    64
#define KS      3
#define KDIM    (CIN * KS * KS)          // 144
#define IH      10                       // 8 output rows + 2 halo rows
#define IW      34                       // 32 output cols + 2 halo cols
#define WSTR    72                       // padded row stride of weight tile (bank-conflict free)
#define S_IN_ELEMS (CIN * IH * IW)       // 5440 words
#define S_W_ELEMS  (KDIM * WSTR)         // 10368 words

__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(256, 2)
conv3x3_min_tanh_tf32(const float* __restrict__ x,
                      const float* __restrict__ w,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      int H, int W)
{
    extern __shared__ uint32_t smem[];
    uint32_t* s_in = smem;                 // [16][10][34]
    uint32_t* s_w  = smem + S_IN_ELEMS;    // [144][72]

    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    const int n   = blockIdx.z;
    const int oy0 = blockIdx.y * 8;
    const int ox0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;     // groupID (row within 8-row group)
    const int t = lane & 3;      // threadID_in_group

    // ---- Stage TF32-rounded input halo into shared memory ----
    const float* xn = x + (size_t)n * CIN * H * W;
    for (int i = tid; i < S_IN_ELEMS; i += 256) {
        const int c  = i / (IH * IW);
        const int r  = i - c * (IH * IW);
        const int iy = r / IW;
        const int ix = r - iy * IW;
        const int gy = oy0 + iy;
        const int gx = ox0 + ix;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_in[i] = f2tf32(v);
    }

    // ---- Stage TF32-rounded weights, transposed to [K][N] with padded stride ----
    for (int i = tid; i < KOUT * KDIM; i += 256) {
        const int k  = i / KDIM;      // output channel
        const int kk = i - k * KDIM;  // reduction index (c, ky, kx)
        s_w[kk * WSTR + k] = f2tf32(w[i]);
    }
    __syncthreads();

    // ---- Accumulators initialized with bias ----
    float acc[2][8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const float b0 = bias[nt * 8 + 2 * t];
        const float b1 = bias[nt * 8 + 2 * t + 1];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[j][nt][0] = b0;
            acc[j][nt][1] = b1;
            acc[j][nt][2] = b0;
            acc[j][nt][3] = b1;
        }
    }

    // ---- Implicit GEMM over K = 144 in steps of 8 ----
    #pragma unroll
    for (int s = 0; s < KDIM / 8; ++s) {
        const int kA = s * 8 + t;
        const int kB = kA + 4;

        uint32_t b[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            b[nt][0] = s_w[kA * WSTR + nt * 8 + g];
            b[nt][1] = s_w[kB * WSTR + nt * 8 + g];
        }

        // Decode (c, ky, kx) for the two K indices held by this thread
        const int cA = kA / 9, rA = kA - cA * 9, kyA = rA / 3, kxA = rA - kyA * 3;
        const int cB = kB / 9, rB = kB - cB * 9, kyB = rB / 3, kxB = rB - kyB * 3;

        uint32_t a[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pc0 = j * 16 + g;     // pixel row g in m16 tile j
            const int pc1 = pc0 + 8;        // pixel row g+8
            a[j][0] = s_in[cA * (IH * IW) + (warp + kyA) * IW + pc0 + kxA];
            a[j][1] = s_in[cA * (IH * IW) + (warp + kyA) * IW + pc1 + kxA];
            a[j][2] = s_in[cB * (IH * IW) + (warp + kyB) * IW + pc0 + kxB];
            a[j][3] = s_in[cB * (IH * IW) + (warp + kyB) * IW + pc1 + kxB];
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                mma_tf32(acc[j][nt], a[j], b[nt]);
            }
        }
    }

    // ---- Epilogue: min over 64 channels, then tanh(tanh(.)) ----
    const float INF = __int_as_float(0x7f800000);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float mlo = INF, mhi = INF;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mlo = fminf(mlo, fminf(acc[j][nt][0], acc[j][nt][1]));
            mhi = fminf(mhi, fminf(acc[j][nt][2], acc[j][nt][3]));
        }
        // Reduce across the quad (lanes sharing the same g)
        mlo = fminf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1));
        mlo = fminf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
        mhi = fminf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1));
        mhi = fminf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));

        if (t == 0) {
            const int oy = oy0 + warp;
            const int ox = ox0 + j * 16 + g;
            if (oy < OH && ox < OW)
                out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(mlo));
            if (oy < OH && ox + 8 < OW)
                out[((size_t)n * OH + oy) * OW + ox + 8] = tanhf(tanhf(mhi));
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
                weight.size(2) == KS && weight.size(3) == KS,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.size(0) == KOUT, "bias must be [64]");
    TORCH_CHECK(x.size(2) >= KS && x.size(3) >= KS, "input spatial size too small");

    const int N  = x.size(0);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 block(256);
    dim3 grid((OW + 31) / 32, (OH + 7) / 8, N);
    const size_t smem_bytes = (size_t)(S_IN_ELEMS + S_W_ELEMS) * sizeof(uint32_t);

    cudaFuncSetAttribute(conv3x3_min_tanh_tf32,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv3x3_min_tanh_tf32<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor weight, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_conv_min_tanh_tf32_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh.
    The convolution runs as a TF32 tensor-core implicit GEMM, and the channel min
    and double tanh are fused into the accumulator epilogue. The conv parameters
    stay in nn.Conv2d so the state dict and initialization are unchanged.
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
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
