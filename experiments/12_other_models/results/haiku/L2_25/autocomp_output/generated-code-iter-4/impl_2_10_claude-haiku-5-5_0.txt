import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor cores for cuDNN convolutions and let cuDNN autotune.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Channel-min + bias + double tanh over a CHANNELS-LAST conv output.
# Storage is [N,H,W,C], so each pixel's C channels are contiguous.
# One warp handles one pixel: lanes read consecutive floats per iteration
# (coalesced), then reduce with warp shuffles.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>
#include <algorithm>

__global__ void min_bias_tanh2_nhwc_kernel(const float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int C, int64_t npix) {
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t warps_per_grid = (int64_t)gridDim.x * warps_per_block;
    int64_t pix = (int64_t)blockIdx.x * warps_per_block + (threadIdx.x >> 5);

    for (; pix < npix; pix += warps_per_grid) {
        const float* row = y + pix * C;
        float m = INFINITY;
        #pragma unroll 2
        for (int c = lane; c < C; c += 32) {
            m = fminf(m, __ldg(row + c) + __ldg(bias + c));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fminf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) {
            out[pix] = tanhf(tanhf(m));
        }
    }
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "fused_min_bias_tanh2: y must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(C % 32 == 0, "fused_min_bias_tanh2: channel count must be a multiple of 32");
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t npix = N * H * W;
    auto out = torch::empty({N, 1, H, W}, y.options());
    if (npix == 0) return out;

    const int block = 256;                    // 8 warps per block, one pixel per warp
    int64_t needed = (npix + 7) / 8;
    int grid = (int)std::min<int64_t>(needed, 4096);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nhwc_kernel<<<grid, block, 0, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, npix);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution run in channels-last format so cuDNN writes NHWC output directly
    (no NHWC->NCHW transpose), followed by a fused channel-wise min with bias add
    and double tanh (custom warp-per-pixel CUDA kernel).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        # Bias is applied inside the fused kernel, so the conv runs without it.
        y = F.conv2d(x_cl, w_cl, None)
        # Already NHWC-contiguous from cuDNN; this call is a no-op guard.
        y = y.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        return self.fused.fused_min_bias_tanh2_cuda(y, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
