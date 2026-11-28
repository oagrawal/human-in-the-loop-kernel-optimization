import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused Winograd F(2x2,3x3) convolution (16 -> 64 channels, valid, with bias)
# + min over output channels (keepdim) + tanh + tanh.
#
# Per block: 16x16 output pixels = 8x8 Winograd tiles of 2x2 outputs, one image.
# Phase 1: each thread transforms (c, tile) input patches (4x4, read straight
#          from global/L1) into V[c][e][t] in shared memory (64 KB).
# Phase 2: thread = (tile t, k-group g). Each group owns 16 output channels,
#          processed as 4 slabs of 4 channels. Per slab the thread keeps
#          4 x 16 accumulators in registers, reduces over c using V (smem) and
#          U (warp-uniform broadcast, float4 loads), then applies the output
#          transform + bias and folds into a running per-pixel minimum.
# Phase 3: min over the 4 k-groups via shared memory, then tanh(tanh(.)) and store.

fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define CIN     16
#define KOUT    64
#define NE      16          // Winograd F(2,3) transform points (4x4)
#define TX      8           // tiles per block along x
#define TY      8           // tiles per block along y
#define NT      (TX * TY)   // 64 tiles per block
#define KG      4           // k-groups per block
#define KPG     (KOUT / KG) // 16 output channels per group
#define KSLAB   4           // output channels per register slab
#define THREADS 256         // NT * KG

// V = Bt * d * B   (d: 4x4 input patch, flat row-major)
__device__ __forceinline__ void wino_input(const float* d, float* V) {
    float t[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        t[0 * 4 + j] = d[0 * 4 + j] - d[2 * 4 + j];
        t[1 * 4 + j] = d[1 * 4 + j] + d[2 * 4 + j];
        t[2 * 4 + j] = d[2 * 4 + j] - d[1 * 4 + j];
        t[3 * 4 + j] = d[1 * 4 + j] - d[3 * 4 + j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* r = t + i * 4;
        V[i * 4 + 0] = r[0] - r[2];
        V[i * 4 + 1] = r[1] + r[2];
        V[i * 4 + 2] = r[2] - r[1];
        V[i * 4 + 3] = r[1] - r[3];
    }
}

// Y = At * m * A   (m: 4x4 flat, Y: 2x2 flat)
__device__ __forceinline__ void wino_output(const float* m, float* Y) {
    float t[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        t[j]     = m[j] + m[4 + j] + m[8 + j];
        t[4 + j] = m[4 + j] - m[8 + j] - m[12 + j];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float* r = t + 4 * i;
        Y[i * 2 + 0] = r[0] + r[1] + r[2];
        Y[i * 2 + 1] = r[1] - r[2] - r[3];
    }
}

// U = G * g * Gt   (g: 3x3 flat, U: 4x4 flat)
__device__ __forceinline__ void wino_weight(const float* g, float* U) {
    float t[12];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        t[j]     = g[j];
        t[3 + j] = 0.5f * (g[j] + g[3 + j] + g[6 + j]);
        t[6 + j] = 0.5f * (g[j] - g[3 + j] + g[6 + j]);
        t[9 + j] = g[6 + j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* r = t + 3 * i;
        U[i * 4 + 0] = r[0];
        U[i * 4 + 1] = 0.5f * (r[0] + r[1] + r[2]);
        U[i * 4 + 2] = 0.5f * (r[0] - r[1] + r[2]);
        U[i * 4 + 3] = r[2];
    }
}

// U[k][c][e] for all 64x16 filters.
__global__ void winograd_weight_kernel(const float* __restrict__ w,
                                       float* __restrict__ U)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // k * CIN + c
    if (idx >= KOUT * CIN) return;
    float g[9];
    float u[16];
    const float* gp = w + idx * 9;
#pragma unroll
    for (int i = 0; i < 9; ++i) g[i] = gp[i];
    wino_weight(g, u);
    float* up = U + idx * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) up[i] = u[i];
}

__global__ void __launch_bounds__(THREADS, 2)
fused_wino_conv_min_tanh_kernel(const float* __restrict__ x,
                                const float* __restrict__ U,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int H, int W, int OH, int OW)
{
    extern __shared__ float smem[];
    float* s_V   = smem;                    // [CIN][NE][NT]  = 16 * 16 * 64
    float* s_min = smem + CIN * NE * NT;    // [KG][NT][4]    = 4 * 64 * 4

    const int tid = threadIdx.x;
    const int n   = blockIdx.z;
    const int tile_base_y = blockIdx.y * TY;
    const int tile_base_x = blockIdx.x * TX;

    // ---------------- Phase 1: input transform into shared memory ----------------
    const float* xn = x + (size_t)n * CIN * H * W;
#pragma unroll
    for (int q = 0; q < (CIN * NT) / THREADS; ++q) {        // 4 pairs per thread
        const int p  = tid + q * THREADS;                    // 0..1023
        const int c  = p / NT;
        const int t  = p % NT;
        const int gy = tile_base_y + t / TX;
        const int gx = tile_base_x + t % TX;
        const int r0 = 2 * gy;
        const int c0 = 2 * gx;
        const float* xc = xn + (size_t)c * H * W;

        float d[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int yy = r0 + i;
                const int xx = c0 + j;
                d[i * 4 + j] = (yy < H && xx < W)
                                   ? __ldg(xc + (size_t)yy * W + xx)
                                   : 0.f;
            }
        }
        float V[16];
        wino_input(d, V);

        float* dst = s_V + c * (NE * NT) + t;
#pragma unroll
        for (int e = 0; e < NE; ++e) dst[e * NT] = V[e];
    }
    __syncthreads();

    // ---------------- Phase 2: Winograd-domain channel reduction ----------------
    const int g = tid / NT;     // k-group 0..3
    const int t = tid % NT;     // tile 0..63
    const float INF = __int_as_float(0x7f800000);
    float mn[4] = {INF, INF, INF, INF};
    const float* sVt = s_V + t;

#pragma unroll 1
    for (int s = 0; s < KPG / KSLAB; ++s) {              // 4 slabs of 4 channels
        const int kbase = g * KPG + s * KSLAB;
        const float* Uk = U + (size_t)kbase * CIN * NE;

        float acc[KSLAB][NE];
#pragma unroll
        for (int kk = 0; kk < KSLAB; ++kk)
#pragma unroll
            for (int e = 0; e < NE; ++e) acc[kk][e] = 0.f;

#pragma unroll 2
        for (int c = 0; c < CIN; ++c) {
            float v[NE];
#pragma unroll
            for (int e = 0; e < NE; ++e) v[e] = sVt[c * (NE * NT) + e * NT];

#pragma unroll
            for (int kk = 0; kk < KSLAB; ++kk) {
                const float4* up =
                    reinterpret_cast<const float4*>(Uk + kk * CIN * NE + c * NE);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = __ldg(up + q);
                    acc[kk][4 * q + 0] = fmaf(u4.x, v[4 * q + 0], acc[kk][4 * q + 0]);
                    acc[kk][4 * q + 1] = fmaf(u4.y, v[4 * q + 1], acc[kk][4 * q + 1]);
                    acc[kk][4 * q + 2] = fmaf(u4.z, v[4 * q + 2], acc[kk][4 * q + 2]);
                    acc[kk][4 * q + 3] = fmaf(u4.w, v[4 * q + 3], acc[kk][4 * q + 3]);
                }
            }
        }

        // Output transform, bias, running min over output channels.
#pragma unroll
        for (int kk = 0; kk < KSLAB; ++kk) {
            float Y[4];
            wino_output(acc[kk], Y);
            const float bk = __ldg(bias + kbase + kk);
#pragma unroll
            for (int p = 0; p < 4; ++p) mn[p] = fminf(mn[p], Y[p] + bk);
        }
    }

    // ---------------- Phase 3: reduce over k-groups, epilogue, store ----------------
#pragma unroll
    for (int p = 0; p < 4; ++p) s_min[(g * NT + t) * 4 + p] = mn[p];
    __syncthreads();

    const int t2 = tid >> 2;    // tile 0..63
    const int p2 = tid & 3;     // pixel within 2x2 patch
    float m = s_min[t2 * 4 + p2];
#pragma unroll
    for (int g2 = 1; g2 < KG; ++g2)
        m = fminf(m, s_min[(g2 * NT + t2) * 4 + p2]);

    const float y = tanhf(tanhf(m));
    const int gy = tile_base_y + t2 / TX;
    const int gx = tile_base_x + t2 % TX;
    const int oy = 2 * gy + (p2 >> 1);
    const int ox = 2 * gx + (p2 & 1);
    if (oy < OH && ox < OW) {
        out[((size_t)n * OH + oy) * OW + ox] = y;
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
    const int tiles_x = (OW + 1) / 2;
    const int tiles_y = (OH + 1) / 2;

    auto stream = at::cuda::getCurrentCUDAStream();

    // Weight transform (once per forward, tiny).
    auto U = torch::empty({KOUT, CIN, 4, 4}, x.options());
    winograd_weight_kernel<<<(KOUT * CIN + 255) / 256, 256, 0, stream>>>(
        weight.data_ptr<float>(), U.data_ptr<float>());

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const size_t smem_bytes = (size_t)(CIN * NE * NT + KG * NT * 4) * sizeof(float);
    cudaFuncSetAttribute(fused_wino_conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    dim3 grid((tiles_x + TX - 1) / TX, (tiles_y + TY - 1) / TY, N);
    fused_wino_conv_min_tanh_kernel<<<grid, THREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        U.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        H, W, OH, OW);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, "
    "torch::Tensor weight, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_wino_conv_min_tanh_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Conv2d (3x3, valid) -> channel-wise min (keepdim) -> tanh -> tanh,
    computed by a fused Winograd F(2x2,3x3) CUDA kernel. The conv parameters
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
