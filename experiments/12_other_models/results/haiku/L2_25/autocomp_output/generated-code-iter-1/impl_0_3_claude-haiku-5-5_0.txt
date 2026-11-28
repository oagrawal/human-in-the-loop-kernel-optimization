import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: per-channel bias add + min over channel dim + tanh(tanh(.))
# Reads the raw convolution output once, writes an (N, 1, H, W) tensor directly.
fused_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_bias_tanh2_kernel(
    const float* __restrict__ y,
    const float* __restrict__ b,
    float* __restrict__ out,
    int C,
    int HW)
{
    extern __shared__ float sb[];
    // Stage the per-channel bias in shared memory (all threads read all of it).
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sb[c] = b[c];
    }
    __syncthreads();

    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (p >= HW) return;

    // Base pointer for batch n, spatial position p; channel stride is HW.
    const float* base = y + (long long)n * C * HW + p;

    // Initialize with channel 0 (bias included), then reduce over remaining channels.
    float m = base[0] + sb[0];
    #pragma unroll 8
    for (int c = 1; c < C; ++c) {
        float v = base[(long long)c * HW] + sb[c];
        // Propagate NaN like torch.min does; otherwise plain minimum.
        if (v < m || v != v) m = v;
    }

    // Two chained tanh operations, as in the original model.
    out[(long long)n * HW + p] = tanhf(tanhf(m));
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor b) {
    TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "y must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be 4D (N, C, H, W)");

    y = y.contiguous();
    b = b.contiguous();

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;

    TORCH_CHECK(b.numel() == C, "bias size must match channel count");

    auto out = torch::empty({N, 1, H, W}, y.options());

    const int block = 256;
    dim3 grid((HW + block - 1) / block, N);
    size_t shmem = sizeof(float) * C;

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_min_bias_tanh2_kernel<<<grid, block, shmem, stream>>>(
        y.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        C,
        HW);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor b);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_src,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution followed by a fused (bias + channel-min + tanh + tanh) CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._fused = fused_ops

    def forward(self, x):
        # Convolution without bias; bias is applied inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None, stride=1, padding=0)
        return self._fused.fused_min_bias_tanh2_cuda(y.contiguous(), self.conv.bias.contiguous())


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
