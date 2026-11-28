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

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// NCHW (contiguous) input. One thread per output pixel p = n*HW + hw.
// Adjacent threads read adjacent hw addresses -> coalesced loads per channel.
// The bias vector (C floats) is staged once per block in shared memory.
// Computes out[p] = tanh(tanh(min_c (y[n,c,hw] + bias[c]))).
__global__ void fused_bias_min_tanh_nchw_kernel(const float* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int HW, int total_pixels) {
    extern __shared__ float s_bias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        s_bias[i] = bias[i];
    }
    __syncthreads();

    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels) return;

    int n = p / HW;
    int hw = p - n * HW;
    const float* base = y + (size_t)n * (size_t)C * (size_t)HW + hw;

    float m = INFINITY;
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        m = fminf(m, base[(size_t)c * HW] + s_bias[c]);
    }

    out[p] = tanh2(m);
}

torch::Tensor fused_bias_min_tanh_nchw(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous in NCHW layout");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;
    const int total_pixels = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pixels == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (total_pixels + BLOCK - 1) / BLOCK;
    const size_t smem = (size_t)C * sizeof(float);

    fused_bias_min_tanh_nchw_kernel<<<blocks, BLOCK, smem, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        C, HW, total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nchw(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nchw_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nchw"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution kept in NCHW end-to-end (no channels-last round trip), followed by
    a fused CUDA kernel computing: min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous()  # no-op for NCHW contiguous input
        # Conv without bias; bias is added inside the fused reduction kernel.
        y = F.conv2d(x, self.conv.weight, None)
        return _fused_ext.fused_bias_min_tanh_nchw(y, self.conv.bias.contiguous())
