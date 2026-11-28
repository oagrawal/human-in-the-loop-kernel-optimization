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
#define WARPS_PER_BLOCK (BLOCK / 32)

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Warp-per-pixel kernel operating on a channels_last (NHWC-ordered) conv output.
// Each pixel's C channel values are contiguous in memory, so the reduction over
// channels is a coalesced read. Bias is staged in shared memory, each lane
// strides over channels, and a warp shuffle reduces the minimum.
// Pixel index (n*H*W + h*W + w) equals the flat index of the contiguous [N,1,H,W] output.
__global__ void fused_bias_min_tanh_nhwc_kernel(const float* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int P) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int pix  = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (pix >= P) return;  // uniform per warp, safe with shuffles

    const float* row = y + (size_t)pix * C;
    float m = INFINITY;
    for (int c = lane; c < C; c += 32) {
        m = fminf(m, row[c] + sbias[c]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if (lane == 0) {
        out[pix] = tanh2(m);
    }
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be channels_last contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int P = N * H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (P == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (P + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const size_t smem = (size_t)C * sizeof(float);

    fused_bias_min_tanh_nhwc_kernel<<<blocks, BLOCK, smem, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, P);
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
    Convolution run end-to-end in channels_last (cuDNN native NHWC, no layout
    transposes), followed by a fused CUDA kernel computing:
    min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Let cuDNN benchmark candidate algorithms for the fixed shape.
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)  # output stays channels_last
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
