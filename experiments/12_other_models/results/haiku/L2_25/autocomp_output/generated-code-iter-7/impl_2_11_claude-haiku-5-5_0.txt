import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune the algorithm for the real shape.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused kernel on contiguous NCHW input:
#   out[n,0,p] = tanh(tanh(min_c(y[n,c,p] + bias[c])))
# One thread per output pixel (n, p). Adjacent threads have adjacent p, so each
# warp load of y[n, c, p..p+31] is a contiguous 128-byte transaction. The bias
# value for a given c is the same across the warp and is served by broadcast.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void min_bias_tanh2_nchw_kernel(const float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int C, int HW, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;

    // Element (n, c, p) lives at n*C*HW + c*HW + p in NCHW contiguous memory.
    const float* base = y + (size_t)n * (size_t)C * (size_t)HW + p;

    float m = INFINITY;
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        m = fminf(m, base[(size_t)c * HW] + bias[c]);
    }
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(),
                "fused_min_bias_tanh2: y must be NCHW contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;
    int64_t total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    const int block = 256;
    const int grid = (int)((total + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nchw_kernel<<<grid, block, 0, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)HW, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nchw",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (native NCHW, TF32 tensor cores, cuDNN autotuned) followed by a
    fused channel-wise min with bias add and double tanh.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        # Bias-free conv on native NCHW tensors; bias is applied inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None)
        y = y.contiguous()  # no-op when the conv output is already NCHW contiguous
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
