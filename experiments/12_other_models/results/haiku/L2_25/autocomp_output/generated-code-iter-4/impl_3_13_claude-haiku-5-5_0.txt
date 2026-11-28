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

#define WARPS_PER_BLOCK 8
#define THREADS (WARPS_PER_BLOCK * 32)
#define MAX_BLOCKS 2048

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Input y is channels-last: element (pixel p, channel c) lives at p*C + c,
// where p = n*H*W + h*W + w. One warp owns one pixel at a time. Lanes read
// that pixel's C contiguous channels (coalesced), reduce min(y + bias) in
// registers, then combine across the warp with shuffles. Warps grid-stride
// over pixels so the kernel works for any C and any N*H*W.
__global__ void min_bias_tanh_nhwc_kernel(const float* __restrict__ y,
                                          const float* __restrict__ bias,
                                          float* __restrict__ out,
                                          int C, int total_pix) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;

    for (int p = gwarp; p < total_pix; p += nwarps) {
        const float* row = y + (size_t)p * C;
        float m = INFINITY;
        #pragma unroll 4
        for (int c = lane; c < C; c += 32) {
            m = fminf(m, row[c] + bias[c]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) {
            out[p] = tanh2(m);
        }
    }
}

torch::Tensor min_bias_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(torch::MemoryFormat::ChannelsLast),
                "y must be channels-last contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int total_pix = N * H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pix == 0) return out;

    const int64_t blocks64 = (total_pix + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int blocks = (int)(blocks64 < MAX_BLOCKS ? blocks64 : MAX_BLOCKS);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh_nhwc_kernel<<<blocks, THREADS, 0, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        C, total_pix);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor min_bias_tanh_nhwc(torch::Tensor y, torch::Tensor bias);"

_ext = load_inline(
    name="min_bias_tanh_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["min_bias_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution (cuDNN, channels-last NHWC kernels, TF32 allowed, autotuned)
    followed by a fused CUDA reduction: min over channels of (conv + bias),
    then tanh(tanh(.)). The conv output stays in NHWC, so no NCHW<->NHWC
    transposes are needed.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        # cuDNN returns a channels-last output when its inputs are channels-last.
        y = F.conv2d(x_cl, w_cl, None)
        y = y.contiguous(memory_format=torch.channels_last)  # no-op on this path
        return _ext.min_bias_tanh_nhwc(y, self.conv.bias.contiguous())
