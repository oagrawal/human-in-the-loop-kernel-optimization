import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel source
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx >= total_elements) return;

    // Map 1D thread index to (n, h, w) coordinates
    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    int base_idx = n * C * H * W + h * W + w;
    int channel_stride = H * W;

    // Load first channel directly
    float min_val = x[base_idx];
    
    // Unrolled loop over remaining channels.
    // Using standard indexing here ensures maximum compatibility with CUDA 13.0
    // while the compiler automatically optimizes the broadcast pattern for A100.
    #pragma unroll
    for (int c = 1; c < C; ++c) {
        float val = x[base_idx + c * channel_stride];
        if (val < min_val) min_val = val;
    }

    // Apply tanh twice as in the original code
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) matches torch.min(..., dim=1, keepdim=True)[0]
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Optimized launch configuration:
    // threads = 32 (warp size) ensures efficient warp-level execution
    // blocks = ceil(N*H*W / 32)
    int threads = 32;
    int blocks = (N * H * W + threads - 1) / threads;

    fused_min_tanh_kernel<<<blocks, threads, 0>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W
    );
    return out;
}
"""

# C++ wrapper source
cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

# Compile and load the custom extension
_custom_ops = load_inline(
    name='fused_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '-arch=nvidia80', '--expt-relaxed-constexpr', '-use_fast_math'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
