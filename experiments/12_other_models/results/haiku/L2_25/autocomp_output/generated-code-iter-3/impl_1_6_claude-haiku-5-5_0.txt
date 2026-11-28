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
#include <cuda_runtime.h>
#include <math.h>

// Hard-coded tiling parameters for the target problem:
//   C_IN = 16, C_OUT = 64, K = 3, 128 threads/block, one output pixel per thread.
#define C_IN     16
#define C_OUT    64
#define KSZ      3
#define K_TOT    (C_IN * KSZ * KSZ)       // 144
#define TILE_W   128                       // output pixels per block (row segment)
#define IN_W     (TILE_W + KSZ - 1)        // 130 input columns per tile
#define THREADS  128

// Shared memory layout (floats):
//   sIn : [C_IN][KSZ][IN_W]   = 16*3*130 = 6240  (input halo for one output row)
//   sW  : [K_TOT][C_OUT]      = 144*64  = 9216  (weights, transposed for broadcast float4 reads)
//   sB  : [C_OUT]             = 64
#define SIN_SZ   (C_IN * KSZ * IN_W)
#define SW_SZ    (K_TOT * C_OUT)
#define SB_SZ    (C_OUT)
#define SMEM_FLOATS (SIN_SZ + SW_SZ + SB_SZ)

__global__ void __launch_bounds__(THREADS)
fused_conv_min_tanh_kernel(
        const float* __restrict__ x,      // [N, C_IN, H, W]
        const float* __restrict__ w,      // [C_OUT, C_IN, KSZ, KSZ]
        const float* __restrict__ bias,   // [C_OUT]
        float* __restrict__ out,          // [N, 1, OH, OW]
        int H, int W, int OH, int OW) {

    extern __shared__ float smem[];
    float* sIn = smem;
    float* sW  = smem + SIN_SZ;
    float* sB  = sW + SW_SZ;

    const int tile = blockIdx.x;
    const int oh   = blockIdx.y;
    const int n    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int w0   = tile * TILE_W;
    const int ow   = w0 + tid;

    // Stage weights once per CTA, transposed to [k][oc] so that for a fixed k
    // the 64 output-channel weights are contiguous (float4 broadcast reads).
    for (int i = tid; i < SW_SZ; i += THREADS) {
        int oc = i / K_TOT;
        int k  = i - oc * K_TOT;
        sW[k * C_OUT + oc] = w[i];
    }
    if (tid < SB_SZ) {
        sB[tid] = bias[tid];
    }

    // Stage input halo: rows oh..oh+2, columns w0..w0+129, all 16 channels.
    // Index e = ci*(3*IN_W) + r*IN_W + col; consecutive threads read consecutive columns.
    for (int e = tid; e < SIN_SZ; e += THREADS) {
        int col = e % IN_W;
        int r   = (e / IN_W) % KSZ;
        int ci  = e / (IN_W * KSZ);
        int iw  = w0 + col;
        float v = 0.0f;
        if (iw < W) {
            v = x[((n * C_IN + ci) * H + (oh + r)) * W + iw];
        }
        sIn[e] = v;
    }
    __syncthreads();

    float acc[C_OUT];
    #pragma unroll
    for (int i = 0; i < C_OUT; ++i) acc[i] = 0.0f;

    // Implicit GEMM over K = C_IN*3*3: for each (ci, kh, kw) one input value per
    // thread is multiplied with the 64 weights of that k, accumulated into 64 registers.
    #pragma unroll 4
    for (int ci = 0; ci < C_IN; ++ci) {
        #pragma unroll
        for (int kh = 0; kh < KSZ; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < KSZ; ++kw) {
                const float v = sIn[ci * (KSZ * IN_W) + kh * IN_W + tid + kw];
                const int k = ci * (KSZ * KSZ) + kh * KSZ + kw;
                const float4* wp = reinterpret_cast<const float4*>(sW + k * C_OUT);
                #pragma unroll
                for (int j = 0; j < C_OUT / 4; ++j) {
                    const float4 wv = wp[j];
                    acc[4 * j + 0] = fmaf(v, wv.x, acc[4 * j + 0]);
                    acc[4 * j + 1] = fmaf(v, wv.y, acc[4 * j + 1]);
                    acc[4 * j + 2] = fmaf(v, wv.z, acc[4 * j + 2]);
                    acc[4 * j + 3] = fmaf(v, wv.w, acc[4 * j + 3]);
                }
            }
        }
    }

    // Epilogue: add bias, reduce min over channels in registers, then tanh(tanh(.)).
    // tanh is monotonic, so min commutes with it.
    if (ow < OW) {
        float m = INFINITY;
        #pragma unroll
        for (int oc = 0; oc < C_OUT; ++oc) {
            m = fminf(m, acc[oc] + sB[oc]);
        }
        out[(n * OH + oh) * OW + ow] = tanhf(tanhf(m));
    }
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D [N, C, H, W]");
    TORCH_CHECK(x.size(1) == C_IN, "x must have C_IN = 16 channels");
    TORCH_CHECK(weight.dim() == 4 && weight.size(0) == C_OUT && weight.size(1) == C_IN &&
                weight.size(2) == KSZ && weight.size(3) == KSZ,
                "weight must be [64, 16, 3, 3]");
    TORCH_CHECK(bias.numel() == C_OUT, "bias must have 64 elements");

    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    const int64_t N = x.size(0);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t OH = H - (KSZ - 1);
    const int64_t OW = W - (KSZ - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 convolution");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    dim3 grid((unsigned int)((OW + TILE_W - 1) / TILE_W), (unsigned int)OH, (unsigned int)N);
    const size_t smem_bytes = SMEM_FLOATS * sizeof(float);

    cudaFuncSetAttribute(fused_conv_min_tanh_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)smem_bytes);

    fused_conv_min_tanh_kernel<<<grid, THREADS, smem_bytes,
                                 at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), (int)H, (int)W, (int)OH, (int)OW);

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
    Conv2d -> channel-wise min (with bias) -> tanh -> tanh.
    The convolution, bias add, channel min, and both tanh calls are fused into a
    single CUDA kernel. The raw conv output is never materialized in global memory.
    nn.Conv2d is kept only as the parameter container.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_conv.fused_conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
