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

#define TILE_PIX 128   // pixels per block; blockDim.x == TILE_PIX

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// y: channels-last [N,C,H,W] viewed as [P, C] with P = N*H*W pixels.
// A block owns TILE_PIX consecutive pixels, which are one contiguous span of
// npix*C floats. Phase 1: coalesced float4 streaming load, bias added, staged
// to shared memory with row stride S = C+1 (odd -> conflict-free row reads).
// Phase 2: thread t reduces pixel t over channels and applies tanh(tanh(.)).
__global__ void fused_bias_min_tanh_tile_kernel(const float4* __restrict__ y4,
                                                const float4* __restrict__ bias4,
                                                float* __restrict__ out,
                                                int C, int total_pixels) {
    extern __shared__ float s[];            // [TILE_PIX][C+1]
    const int S  = C + 1;
    const int C4 = C >> 2;
    const int pix0 = blockIdx.x * TILE_PIX;
    const int npix = min(TILE_PIX, total_pixels - pix0);
    const int nvec = npix * C4;             // float4 chunks in this tile
    const float4* src = y4 + (size_t)pix0 * C4;

    for (int k = threadIdx.x; k < nvec; k += blockDim.x) {
        const float4 v = src[k];            // consecutive threads -> consecutive 16B
        const int c4 = k % C4;
        const int p  = k / C4;
        const float4 b = __ldg(&bias4[c4]);
        float* d = s + p * S + c4 * 4;
        d[0] = v.x + b.x;
        d[1] = v.y + b.y;
        d[2] = v.z + b.z;
        d[3] = v.w + b.w;
    }
    __syncthreads();

    if (threadIdx.x < npix) {
        const float* row = s + threadIdx.x * S;
        float m = INFINITY;
        #pragma unroll 8
        for (int c = 0; c < C; ++c) m = fminf(m, row[c]);
        out[pix0 + threadIdx.x] = tanh2(m);   // out is [N,1,H,W] contiguous
    }
}

torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be in channels-last (NHWC) memory format");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    TORCH_CHECK(C % 4 == 0, "channel count must be divisible by 4");

    const int total_pixels = N * H * W;
    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pixels == 0) return out;

    const size_t smem = (size_t)TILE_PIX * (C + 1) * sizeof(float);
    if (smem > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_bias_min_tanh_tile_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (total_pixels + TILE_PIX - 1) / TILE_PIX;

    fused_bias_min_tanh_tile_kernel<<<blocks, TILE_PIX, smem, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C, total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_tile_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_cl"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Channels-last (NHWC) cuDNN convolution (TF32), followed by a coalesced,
    shared-memory-staged kernel computing min over channels of (conv + bias),
    then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x, self.conv.weight, None)
        y = y.contiguous(memory_format=torch.channels_last)
        return _fused_ext.fused_bias_min_tanh_cl(y, self.conv.bias.contiguous())
