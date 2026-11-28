import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused Conv2d(valid, 3x3, 16->64) + channel-wise min(conv + bias) + tanh(tanh(.))
# One CTA = one output row segment of 128 columns, 8 warps, TF32 mma.sync implicit GEMM.
# The 64-channel conv output never leaves the chip.

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define C_IN        16
#define C_OUT       64
#define KSZ         3
#define TILE_W      128                 // output columns per CTA
#define IN_W        (TILE_W + KSZ - 1)  // 130 input columns per tile
#define IN_ROWS     KSZ                 // 3 input rows per output row
#define W_STRIDE    148                 // 144 + 4 padding (conflict-free B loads)
#define ACC_STRIDE  65                  // odd stride for conflict-light epilogue
#define NTHREADS    256
#define KSTEPS      (C_IN * KSZ * KSZ / 8)   // 18 k-steps of 8

// Round fp32 to TF32 (round-to-nearest-away), returned as fp32 bit pattern.
__device__ __forceinline__ float round_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return __uint_as_float(r);
}

// D = A * B + D ; A: 16x8 (row), B: 8x8 (col), D: 16x8 fp32, TF32 inputs.
__device__ __forceinline__ void mma_m16n8k8_tf32(float* d,
                                                 uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(NTHREADS, 2)
conv_min_tanh2_tf32_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int H, int W) {
    extern __shared__ float smem[];
    float* sIn   = smem;                              // [16][3][130]
    float* sW    = sIn + C_IN * IN_ROWS * IN_W;       // [64][148]
    float* sBias = sW + C_OUT * W_STRIDE;             // [64]

    const int tile = blockIdx.x;
    const int oh   = blockIdx.y;
    const int n    = blockIdx.z;
    const int OH   = H - 2;
    const int OW   = W - 2;
    const int ow0  = tile * TILE_W;
    const int tid  = threadIdx.x;

    // ---- Stage 1: load input tile [16 ch][3 rows][130 cols] (zero-fill beyond W)
    const float* xn = x + (size_t)n * C_IN * H * W;
    for (int idx = tid; idx < C_IN * IN_ROWS * IN_W; idx += NTHREADS) {
        const int cr  = idx / IN_W;
        const int col = idx - cr * IN_W;
        const int c   = cr / IN_ROWS;
        const int r   = cr - c * IN_ROWS;
        const int gc  = ow0 + col;
        float v = 0.0f;
        if (gc < W) v = xn[((size_t)c * H + (oh + r)) * W + gc];
        sIn[idx] = round_tf32(v);
    }

    // ---- Stage 2: load weights [64][144] (padded to 148) and bias
    for (int idx = tid; idx < C_OUT * C_IN * KSZ * KSZ; idx += NTHREADS) {
        const int oc = idx / (C_IN * KSZ * KSZ);
        const int k  = idx - oc * (C_IN * KSZ * KSZ);
        sW[oc * W_STRIDE + k] = round_tf32(w[idx]);
    }
    if (tid < C_OUT) sBias[tid] = bias[tid];
    __syncthreads();

    // ---- Stage 3: TF32 tensor-core implicit GEMM
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;     // groupID
    const int t    = lane & 3;      // threadID in group
    const int pb   = warp * 16;     // first local output pixel of this warp

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
    }

#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        const int k0 = ks * 8 + t;
        const int k1 = k0 + 4;

        // k -> (c, kh, kw) -> smem offset (c*3 + kh)*130 + kw
        const int c0 = k0 / 9;
        const int r0 = k0 - c0 * 9;
        const int off0 = (c0 * IN_ROWS + r0 / 3) * IN_W + (r0 % 3);

        const int c1 = k1 / 9;
        const int r1 = k1 - c1 * 9;
        const int off1 = (c1 * IN_ROWS + r1 / 3) * IN_W + (r1 % 3);

        const float* pa0 = sIn + off0 + pb + g;
        const float* pa1 = sIn + off1 + pb + g;
        const uint32_t a0 = __float_as_uint(pa0[0]);   // row g,   k0
        const uint32_t a1 = __float_as_uint(pa0[8]);   // row g+8, k0
        const uint32_t a2 = __float_as_uint(pa1[0]);   // row g,   k1
        const uint32_t a3 = __float_as_uint(pa1[8]);   // row g+8, k1

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float* pw = sW + (nt * 8 + g) * W_STRIDE + ks * 8 + t;
            const uint32_t b0 = __float_as_uint(pw[0]);  // k0, channel nt*8+g
            const uint32_t b1 = __float_as_uint(pw[4]);  // k1, channel nt*8+g
            mma_m16n8k8_tf32(acc[nt], a0, a1, a2, a3, b0, b1);
        }
    }

    // ---- Stage 4: fused epilogue (bias, channel min, double tanh)
    // sW is no longer needed; alias sAcc[128][65] onto it after a barrier.
    __syncthreads();
    float* sAcc = sW;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int ch = nt * 8 + 2 * t;
        sAcc[(pb + g) * ACC_STRIDE + ch]         = acc[nt][0];
        sAcc[(pb + g) * ACC_STRIDE + ch + 1]     = acc[nt][1];
        sAcc[(pb + g + 8) * ACC_STRIDE + ch]     = acc[nt][2];
        sAcc[(pb + g + 8) * ACC_STRIDE + ch + 1] = acc[nt][3];
    }
    __syncthreads();

    const int p = tid >> 1;     // local output pixel 0..127
    const int h = tid & 1;      // channel half: 0 -> ch 0..31, 1 -> ch 32..63
    const float* row = sAcc + p * ACC_STRIDE + h * 32;
    const float* bb  = sBias + h * 32;

    float m = INFINITY;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        m = fminf(m, row[i] + bb[i]);
    }
    // Both halves live in the same warp (lanes 2i and 2i+1).
    const float m2 = __shfl_xor_sync(0xffffffffu, m, 1);
    m = fminf(m, m2);

    const int ow = ow0 + p;
    if (h == 0 && ow < OW) {
        out[((size_t)n * OH + oh) * OW + ow] = tanhf(tanhf(m));
    }
}

torch::Tensor conv_min_tanh2_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "conv_min_tanh2_forward: x must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "conv_min_tanh2_forward: weight must be CUDA");
    TORCH_CHECK(bias.is_cuda(), "conv_min_tanh2_forward: bias must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_min_tanh2_forward: x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "conv_min_tanh2_forward: weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "conv_min_tanh2_forward: bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "conv_min_tanh2_forward: x must be contiguous NCHW");
    TORCH_CHECK(weight.is_contiguous(), "conv_min_tanh2_forward: weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "conv_min_tanh2_forward: bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == C_IN, "conv_min_tanh2_forward: x must be [N,16,H,W]");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == C_OUT && weight.size(1) == C_IN &&
                weight.size(2) == KSZ && weight.size(3) == KSZ,
                "conv_min_tanh2_forward: weight must be [64,16,3,3]");
    TORCH_CHECK(bias.numel() == C_OUT, "conv_min_tanh2_forward: bias must have 64 elements");

    const int64_t N  = x.size(0);
    const int64_t H  = x.size(2);
    const int64_t W  = x.size(3);
    const int64_t OH = H - (KSZ - 1);
    const int64_t OW = W - (KSZ - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "conv_min_tanh2_forward: input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N == 0) return out;

    const int64_t tiles = (OW + TILE_W - 1) / TILE_W;
    dim3 grid((unsigned)tiles, (unsigned)OH, (unsigned)N);
    const size_t smem_bytes =
        (size_t)(C_IN * IN_ROWS * IN_W + C_OUT * W_STRIDE + C_OUT) * sizeof(float);

    cudaFuncSetAttribute(conv_min_tanh2_tf32_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_tanh2_tf32_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)H, (int)W);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="conv_min_tanh2_tf32",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_tanh2_forward"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d(16->64, 3x3, valid) followed by channel-wise min of (conv + bias),
    then tanh(tanh(.)). The convolution, bias add, channel min and double tanh
    are computed in one fused TF32 tensor-core CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.conv_min_tanh2_forward(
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
