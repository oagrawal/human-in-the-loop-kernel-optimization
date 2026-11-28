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

#define BLOCK 256

// One warp per pixel. Input is NHWC, so the C channel values of a pixel are
// contiguous in memory. Lanes stride over channels, so every load is coalesced.
__global__ void fused_bias_min_tanh_nhwc_kernel(const float* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int npix) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int pix  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;   // warp id == pixel id
    int lane = threadIdx.x & 31;
    if (pix >= npix) return;   // uniform across each warp

    const float* row = y + (size_t)pix * C;                    // C contiguous floats
    float m = INFINITY;
    for (int c = lane; c < C; c += 32) {
        m = fminf(m, row[c] + sbias[c]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fminf(m, __shfl_xor_sync(0xffffffff, m, o));
    }

    if (lane == 0) {
        float t = tanhf(tanhf(m));
        out[pix] = t;   // out is [N,1,H,W] contiguous, pix = n*HW + h*W + w
    }
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be channels_last (NHWC) contiguous");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int npix = N * H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (npix == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const size_t smem = (size_t)C * sizeof(float);
    const int64_t total_threads = (int64_t)npix * 32;
    const int blocks = (int)((total_threads + BLOCK - 1) / BLOCK);

    fused_bias_min_tanh_nhwc_kernel<<<blocks, BLOCK, smem, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        C, npix);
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
    Convolution runs on channels_last (NHWC) tensors so cuDNN's native NHWC
    kernel produces an NHWC output directly, with no transpose back to NCHW.
    A fused warp-per-pixel CUDA kernel then computes
    min over channels of (conv + bias), followed by tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)   # output stays NHWC, no layout conversion
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
