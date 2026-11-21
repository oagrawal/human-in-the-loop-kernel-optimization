import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh with optimized coordinate mapping
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, 
                                      int N, int C, int H, int W, 
                                      unsigned int inv_HW, unsigned int inv_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        // Optimized coordinate mapping using multiplication by inverses
        // n = idx / (H*W)
        unsigned int n = __umul64hi((unsigned long long)idx * inv_HW, 1);
        
        // rem = idx - n * (H*W)
        unsigned int rem = idx - n * (unsigned int)H * W;
        
        // h = rem / W
        unsigned int h = __umul64hi((unsigned long long)rem * inv_W, 1);
        
        // w = rem - h * W
        unsigned int w = rem - h * (unsigned int)W;

        // Compute minimum across channels
        // Base index for (n, h, w) in (N, C, H, W) layout
        int base_idx = n * C * H * W + h * W + w;
        int channel_stride = H * W;

        float min_val = x[base_idx];
        
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c * channel_stride];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Precompute inverses for division-free coordinate mapping
    // inv_D = ceil(2^32 / D)
    unsigned int HW = H * W;
    unsigned int inv_HW = (0xFFFFFFFFu / HW) + 1;
    unsigned int inv_W = (0xFFFFFFFFu / W) + 1;

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    fused_min_tanh_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), 
        N, C, H, W, inv_HW, inv_W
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
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with optimized coordinate mapping.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    return [16, 64, 3]
