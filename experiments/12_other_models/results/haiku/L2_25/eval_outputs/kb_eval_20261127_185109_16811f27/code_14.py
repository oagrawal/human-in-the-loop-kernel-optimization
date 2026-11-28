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
#include <stdint.h>

#define BLOCK 256

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Channels-last (NHWC) input. G = C/4 float4 chunks per pixel, G a power of two <= 32.
// Lanes [k*G, (k+1)*G) of a warp cooperate on pixel pix = gid / G, so a warp's float4
// loads touch 32/G consecutive pixels, which are contiguous in NHWC memory.
// Each lane loads one float4, adds its bias chunk, reduces to a scalar min, then the
// G lanes of each pixel group combine via xor-shuffles inside the group.
// No early return: all lanes stay active so the full-warp shuffles are safe.
// min is exact and order independent; tanh(tanh(.)) is applied once per pixel.
__global__ void fused_bias_min_tanh_warp_kernel(const float4* __restrict__ y4,
                                                const float4* __restrict__ bias4,
                                                float* __restrict__ out,
                                                int G, int total_pixels) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int pix = gid / G;
    const int c4 = gid % G;
    const bool valid = (pix < total_pixels);

    float r = INFINITY;
    if (valid) {
        const float4 v = y4[(size_t)pix * G + c4];
        const float4 b = __ldg(&bias4[c4]);
        const float a0 = v.x + b.x;
        const float a1 = v.y + b.y;
        const float a2 = v.z + b.z;
        const float a3 = v.w + b.w;
        r = fminf(fminf(a0, a1), fminf(a2, a3));
    }

    // Reduce across the G lanes belonging to this pixel (offsets < G stay in group).
    for (int off = G / 2; off > 0; off >>= 1) {
        r = fminf(r, __shfl_xor_sync(0xffffffffu, r, off));
    }

    if (valid && c4 == 0) {
        out[pix] = tanh2(r);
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

    const int G = C / 4;
    TORCH_CHECK(G >= 1 && G <= 32 && (G & (G - 1)) == 0,
                "C/4 must be a power of two no greater than 32");

    const int total_pixels = N * H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pixels == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t total_threads = (int64_t)total_pixels * G;
    const int blocks = (int)((total_threads + BLOCK - 1) / BLOCK);

    fused_bias_min_tanh_warp_kernel<<<blocks, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        G, total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_warp_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_cl"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution run in channels-last (NHWC) so cuDNN produces NHWC output directly,
    followed by a warp-cooperative fused CUDA kernel computing:
    min over channels of (conv + bias), then tanh(tanh(.)).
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
