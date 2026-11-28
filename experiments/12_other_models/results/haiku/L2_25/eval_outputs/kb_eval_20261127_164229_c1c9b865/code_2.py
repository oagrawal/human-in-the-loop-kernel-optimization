import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid conv (16 -> 64 channels, with bias) + min over channels
# + tanh + tanh. The 64-channel intermediate never leaves registers.
#
# Tiling: each block computes a 32x32 output tile for one image. Its 16-channel
# 34x34 input halo is staged in shared memory. Each thread (16x16 threads) owns a
# 2x2 output patch, so every input value loaded from shared memory is reused by
# several FMAs. For each output channel k, the thread accumulates 2x2 values over
# (c, ky, kx), folds them into a running per-pixel minimum, and applies the
# double tanh in the epilogue.

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define CIN   16
#define KOUT  64
#define KS    3
#define TILE  32
#define BX    16
#define BY    16
#define IT    (TILE + KS - 1)   // 34

__global__ void __launch_bounds__(BX * BY)
fused_conv_min_tanh_kernel(const float* __restrict__ x,
                           const float* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ out,
                           int H, int W)
{
    extern __shared__ float s_in[];   // [CIN][IT][IT]

    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    const int n  = blockIdx.z;
    const int oy0 = blockIdx.y * TILE;
    const int ox0 = blockIdx.x * TILE;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * BX + tx;

    // ---- Stage the 16-channel 34x34 input halo into shared memory ----
    const float* xn = x + (size_t)n * CIN * H * W;
    const int total = CIN * IT * IT;
    for (int i = tid; i < total; i += BX * BY) {
        const int c  = i / (IT * IT);
        const int r  = i - c * IT * IT;
        const int iy = r / IT;
        const int ix = r - iy * IT;
        const int gy = oy0 + iy;
        const int gx = ox0 + ix;
        float v = 0.f;
        if (gy < H && gx < W) v = xn[((size_t)c * H + gy) * W + gx];
        s_in[i] = v;
    }
    __syncthreads();

    // ---- Each thread computes a 2x2 patch of outputs ----
    const int lr = 2 * ty;
    const int lc = 2 * tx;
    const float INF = __int_as_float(0x7f800000);
    float mn[2][2] = {{INF, INF}, {INF, INF}};

    for (int k = 0; k < KOUT; ++k) {
        const float b = __ldg(bias + k);
        float a[2][2] = {{b, b}, {b, b}};
        const float* wk = w + k * CIN * KS * KS;

        #pragma unroll 4
        for (int c = 0; c < CIN; ++c) {
            const float* sc = s_in + c * IT * IT + lr * IT + lc;

            // 4x4 input window for this channel (2x2 outputs + 3x3 taps)
            float in[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 p = *reinterpret_cast<const float2*>(sc + r * IT);
                const float2 q = *reinterpret_cast<const float2*>(sc + r * IT + 2);
                in[r][0] = p.x; in[r][1] = p.y;
                in[r][2] = q.x; in[r][3] = q.y;
            }

            const float* wc = wk + c * KS * KS;
            #pragma unroll
            for (int ky = 0; ky < KS; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < KS; ++kx) {
                    const float wv = __ldg(wc + ky * KS + kx);   // warp-uniform broadcast
                    #pragma unroll
                    for (int py = 0; py < 2; ++py) {
                        #pragma unroll
                        for (int px = 0; px < 2; ++px) {
                            a[py][px] = fmaf(wv, in[py + ky][px + kx], a[py][px]);
                        }
                    }
                }
            }
        }

        // Running min over output channels
        #pragma unroll
        for (int py = 0; py < 2; ++py)
            #pragma unroll
            for (int px = 0; px < 2; ++px)
                mn[py][px] = fminf(mn[py][px], a[py][px]);
    }

    // ---- Epilogue: tanh(tanh(min)) and store ----
    #pragma unroll
    for (int py = 0; py < 2; ++py) {
        #pragma unroll
        for (int px = 0; px < 2; ++px) {
            const int gy = oy0 + lr + py;
            const int gx = ox0 + lc + px;
            if (gy < OH && gx < OW) {
                out[((size_t)n * OH + gy) * OW + gx] = tanhf(tanhf(mn[py][px]));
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
                weight.size(2) == KS && weight.size(3) == KS,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.size(0) == KOUT, "bias must be [64]");

    const int N  = x.size(0);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 block(BX, BY);
    dim3 grid((OW + TILE - 1) / TILE, (OH + TILE - 1) / TILE, N);
    const size_t smem_bytes = (size_t)CIN * IT * IT * sizeof(float);

    cudaFuncSetAttribute(fused_conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor weight, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_conv_min_tanh_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (keepdim) -> tanh -> tanh,
    fused into a single custom CUDA kernel. The conv parameters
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
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
