import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>

// One thread per output pixel (n, h, w).
// Fuses: bias add + channel-wise min + tanh + tanh.
__global__ void bias_min_tanh2_kernel(const float* __restrict__ y,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int C, int HW, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;   // index over N*H*W
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;
    const float* base = y + (size_t)n * C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        // Consecutive threads read consecutive p -> coalesced loads
        m = fminf(m, base[(size_t)c * HW] + bias[c]);
    }
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_bias_min_tanh2(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "y must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be 4D [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel dimension");

    int N = y.size(0), C = y.size(1), H = y.size(2), W = y.size(3);
    int HW = H * W;
    int total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    auto stream = c10::cuda::getCurrentCUDAStream();

    bias_min_tanh2_kernel<<<blocks, threads, 0, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        C, HW, total);

    return out;
}
'''

cpp_src = "torch::Tensor fused_bias_min_tanh2(torch::Tensor y, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_bias_min_tanh2",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh2"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Convolution without bias (cuDNN); bias is applied inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None, self.conv.stride,
                     self.conv.padding, self.conv.dilation, self.conv.groups)
        return fused_ops.fused_bias_min_tanh2(y.contiguous(),
                                              self.conv.bias.contiguous())


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
