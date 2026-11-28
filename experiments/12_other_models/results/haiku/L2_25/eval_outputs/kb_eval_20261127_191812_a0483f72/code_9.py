import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core math (matches the original allow_tf32 behaviour).
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused kernel: 3x3 valid convolution (implicit GEMM on TF32 WMMA tensor cores)
# + bias add + channel-wise min + double tanh.  The full-resolution conv output
# is never materialized in global memory.
#
#   out[n,0,oh,ow] = tanh(tanh( min_c( sum_{kh,kw,ci} x[n,oh+kh,ow+kw,ci]*W[c,ci,kh,kw] + bias[c] ) ))
#
# GEMM view: M = output pixels, N = 64 out-channels, K = 9*16 = 144.
# A block processes tiles of 64 consecutive output pixels (persistent grid-stride).
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

constexpr int IC       = 16;          // input channels (fixed by the model)
constexpr int OC       = 64;          // output channels (fixed by the model)
constexpr int KDIM     = 9 * IC;      // 144 = 3*3*16
constexpr int TILE     = 64;          // output pixels per tile
constexpr int NTHREADS = 256;         // 8 warps
constexpr int LDA      = 148;         // padded row stride of A (K=144 + 4)
constexpr int LDB      = OC;          // weight row stride  (64)
constexpr int LDC      = 68;          // padded row stride of accumulator staging
constexpr int SMEM_FLOATS = TILE * LDA + KDIM * LDB;   // 18688 floats = 74752 bytes

__global__ void __launch_bounds__(NTHREADS, 2)
fused_conv_min_tanh2_kernel(const float* __restrict__ x,     // NHWC [N,H,W,16]
                            const float* __restrict__ wf,    // [144][64]
                            const float* __restrict__ bias,  // [64]
                            float* __restrict__ out,         // [N,1,OH,OW]
                            int H, int W, int OH, int OW, int total, int numTiles)
{
    extern __shared__ __align__(256) float smem[];
    float* As = smem;                    // [TILE][LDA]; reused as C [TILE][LDC]
    float* Bs = smem + TILE * LDA;       // [KDIM][LDB]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int mb   = warp >> 1;          // M-block owned by this warp (0..3)
    const int nb0  = (warp & 1) * 2;     // first of two N-blocks (0 or 2)

    // Stage the weights once per block (rounded to TF32).
    for (int i = tid; i < KDIM * OC / 4; i += NTHREADS) {
        float4 v = reinterpret_cast<const float4*>(wf)[i];
        float4 t;
        t.x = wmma::__float_to_tf32(v.x);
        t.y = wmma::__float_to_tf32(v.y);
        t.z = wmma::__float_to_tf32(v.z);
        t.w = wmma::__float_to_tf32(v.w);
        reinterpret_cast<float4*>(Bs)[i] = t;
    }

    const int OHW = OH * OW;

    for (int tile = blockIdx.x; tile < numTiles; tile += gridDim.x) {
        const int t0 = tile * TILE;

        // ---- Gather the 64 x 144 input patch tile into shared memory ----
        // Each (pixel, kh/kw position) is a contiguous 16-channel (64 B) NHWC chunk.
        for (int i = tid; i < TILE * 9 * 4; i += NTHREADS) {
            const int sub = i & 3;               // float4 index within the 16-channel chunk
            const int pc  = i >> 2;              // pixel*9 + kpos
            const int p   = pc / 9;
            const int kc  = pc - p * 9;
            const int kh  = kc / 3;
            const int kw  = kc - kh * 3;
            const int g   = t0 + p;

            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (g < total) {
                const int n   = g / OHW;
                const int rem = g - n * OHW;
                const int oh  = rem / OW;
                const int ow  = rem - oh * OW;
                const size_t off =
                    ((size_t)(n * H + oh + kh) * W + (ow + kw)) * IC + sub * 4;
                v = *reinterpret_cast<const float4*>(x + off);
            }
            float4 t;
            t.x = wmma::__float_to_tf32(v.x);
            t.y = wmma::__float_to_tf32(v.y);
            t.z = wmma::__float_to_tf32(v.z);
            t.w = wmma::__float_to_tf32(v.w);
            *reinterpret_cast<float4*>(As + p * LDA + kc * IC + sub * 4) = t;
        }
        __syncthreads();

        // ---- Tensor-core GEMM: each warp owns two 16x16 accumulator fragments ----
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

#pragma unroll
        for (int k0 = 0; k0 < KDIM; k0 += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(a,  As + mb * 16 * LDA + k0, LDA);
            wmma::load_matrix_sync(b0, Bs + k0 * LDB + nb0 * 16, LDB);
            wmma::load_matrix_sync(b1, Bs + k0 * LDB + (nb0 + 1) * 16, LDB);
            wmma::mma_sync(acc0, a, b0, acc0);
            wmma::mma_sync(acc1, a, b1, acc1);
        }
        __syncthreads();   // all warps finished reading A before it is reused as C

        // ---- Store accumulators to shared memory (aliases A) ----
        float* Cs = As;
        wmma::store_matrix_sync(Cs + mb * 16 * LDC + nb0 * 16,       acc0, LDC, wmma::mem_row_major);
        wmma::store_matrix_sync(Cs + mb * 16 * LDC + (nb0 + 1) * 16, acc1, LDC, wmma::mem_row_major);
        __syncthreads();

        // ---- Fused epilogue: bias add, min over channels, double tanh ----
        // 4 threads per pixel, each covering 16 channels; combine with shuffles.
        {
            const int p = tid >> 2;
            const int q = tid & 3;
            const float* crow = Cs + p * LDC + q * 16;
            const float* bq   = bias + q * 16;

            float m = INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = *reinterpret_cast<const float4*>(crow + 4 * i);
                const int c = 4 * i;
                float b0 = bq[c + 0], b1 = bq[c + 1], b2 = bq[c + 2], b3 = bq[c + 3];
                m = fminf(m, fminf(fminf(v.x + b0, v.y + b1),
                                   fminf(v.z + b2, v.w + b3)));
            }
            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, 2));

            if (q == 0) {
                const int g = t0 + p;
                if (g < total) {
                    out[g] = tanhf(tanhf(m));
                }
            }
        }
        __syncthreads();   // C reads finished before next tile overwrites A
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor wf, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(wf.is_cuda(), "wf must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(wf.scalar_type() == torch::kFloat32, "wf must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "x must be channels_last (NHWC) contiguous");
    TORCH_CHECK(wf.is_contiguous() && wf.numel() == KDIM * OC, "wf must be contiguous [144,64]");
    TORCH_CHECK(bias.is_contiguous() && bias.numel() == OC, "bias must be contiguous [64]");

    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    TORCH_CHECK(C == IC, "input channels must be 16");
    TORCH_CHECK(H >= 3 && W >= 3, "spatial dims must be >= 3");

    const int64_t OH = H - 2;
    const int64_t OW = W - 2;
    auto out = torch::empty({N, 1, OH, OW}, x.options());

    const int64_t total = N * OH * OW;
    if (total == 0) return out;

    const int64_t numTiles = (total + TILE - 1) / TILE;
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t want = 2LL * num_sms;               // ~2 persistent blocks per SM
    const int grid = (int)(numTiles < want ? numTiles : want);

    const size_t smem_bytes = (size_t)SMEM_FLOATS * sizeof(float);
    cudaFuncSetAttribute(fused_conv_min_tanh2_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh2_kernel<<<grid, NTHREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        wf.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)H, (int)W, (int)OH, (int)OW,
        (int)total, (int)numTiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor wf, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_wmma_v1",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3x3 valid convolution fused with channel-wise min (bias added before the min)
    and double tanh.  The conv output is never written to global memory; the
    implicit-GEMM kernel uses TF32 WMMA tensor cores.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        # [OC, IC, 3, 3] -> [3, 3, IC, OC] -> [144, 64]; k = (kh*3+kw)*16 + c
        w = self.conv.weight.permute(2, 3, 1, 0).reshape(9 * 16, 64).contiguous()
        bias = self.conv.bias.contiguous()
        return self.fused.fused_conv_min_tanh2_cuda(x, w, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
