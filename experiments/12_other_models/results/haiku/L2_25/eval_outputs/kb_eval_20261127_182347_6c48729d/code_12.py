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

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// NHWC fused kernel: out[n, 0, p] = tanh(tanh(min_c(y[n, p, c] + bias[c])))
// One thread per pixel, 1-D grid over N*H*W pixels. In channels-last layout the
// C channels of each pixel are contiguous, so no shared-memory staging is needed.
// __launch_bounds__(256, 8) caps registers at 32/thread so 8 blocks (2048
// threads) can be resident per SM.
__global__ void __launch_bounds__(256, 8)
fused_bias_min_tanh_nhwc_kernel(const float* __restrict__ y,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int C, int total_pix) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total_pix) return;

    const float* row = y + (size_t)pix * (size_t)C;
    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        m = fminf(m, __ldg(row + c) + __ldg(bias + c));
    }
    // out is [N, 1, H, W] contiguous, so its flat index equals pix = n*HW + p.
    out[pix] = tanh2(m);
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be channels_last contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N  = y.size(0);
    const int C  = y.size(1);
    const int H  = y.size(2);
    const int W  = y.size(3);
    const int total_pix = N * H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pix == 0) return out;

    const int block = 256;
    const int grid = (total_pix + block - 1) / block;

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_bias_min_tanh_nhwc_kernel<<<grid, block, 0, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, total_pix);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_ext_v2",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution run in channels-last (NHWC) layout so cuDNN's native format is
    used and the full-size NCHW output transpose is eliminated. A occupancy-tuned
    fused CUDA kernel (one thread per pixel, no shared memory) then computes
    min over channels of (conv + bias), followed by tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)  # cuDNN NHWC kernel; output channels_last
        y = y.contiguous(memory_format=torch.channels_last)
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
