import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <math.h>

#define TILE 128  // pixels per block == threads per block

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Input y is channels-last (NHWC) contiguous: element (n,c,h,w) lives at
// ((n*H*W + p) * C + c), where p = h*W + w. Global pixel index g = n*HW + p
// therefore owns the contiguous range [g*C, (g+1)*C), and a tile of
// consecutive pixels [g0, g0+TILE) is one contiguous span of floats.
//
// Shared memory layout:
//   sbias : C floats
//   tile  : TILE rows of (C+1) floats (padded to avoid bank conflicts when
//           each thread walks its own pixel row)
__global__ void fused_nhwc_min_tanh_kernel(const float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int C, int M) {
    extern __shared__ float smem[];
    float* sbias = smem;
    float* tile = smem + C;
    const int ld = C + 1;

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }

    const int g0 = blockIdx.x * TILE;
    const int npix = min(TILE, M - g0);
    const int nelem = npix * C;
    const float* src = y + (size_t)g0 * C;

    // Coalesced staging: consecutive threads read consecutive floats.
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        int p = i / C;
        int c = i - p * C;
        tile[p * ld + c] = src[i];
    }
    __syncthreads();

    if (threadIdx.x < npix) {
        const float* row = tile + threadIdx.x * ld;
        float m = INFINITY;
        #pragma unroll 4
        for (int c = 0; c < C; ++c) {
            m = fminf(m, row[c] + sbias[c]);
        }
        out[g0 + threadIdx.x] = tanh2(m);
    }
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be channels-last contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;
    const int M = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (M == 0) return out;

    const size_t smem = (size_t)(C + TILE * (C + 1)) * sizeof(float);
    TORCH_CHECK(smem <= 160 * 1024, "channel count too large for shared-memory tiling");

    auto stream = at::cuda::getCurrentCUDAStream();
    if (smem > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(fused_nhwc_min_tanh_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int)smem));
    }

    const int blocks = (M + TILE - 1) / TILE;
    fused_nhwc_min_tanh_kernel<<<blocks, TILE, smem, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, M);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution run in channels-last (NHWC) so cuDNN produces NHWC output
    natively (no output transpose), followed by a fused CUDA kernel computing
    min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)
        y = y.contiguous(memory_format=torch.channels_last)  # no-op if already NHWC
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
