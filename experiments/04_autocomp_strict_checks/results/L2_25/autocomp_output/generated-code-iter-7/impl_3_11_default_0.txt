import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W, unsigned int inv_HW, unsigned int inv_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        // Optimization: Replace expensive divisions with multiplication by precomputed reciprocals
        // n = idx / (H * W)  =>  n = (idx * inv_HW) >> 32
        unsigned int n = (unsigned int)(((unsigned long long)idx * inv_HW) >> 32);
        
        // rem = idx - n * (H * W)
        unsigned int rem = idx - n * (unsigned int)((unsigned long long)H * W);
        
        // h = rem / W  =>  h = (rem * inv_W) >> 32
        unsigned int h = (unsigned int)(((unsigned long long)rem * inv_W) >> 32);
        
        // w = rem - h * W
        unsigned int w = rem - h * W;

        // Compute minimum across channels
        float min_val = x[n * C * H * W + h * W + w];
        int base_idx = n * C * H * W + h * W + w;
        int channel_stride = H * W;

        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c * channel_stride];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice as in the original code (FP32 optimized via tanhf)
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) matches torch.min(..., dim=1, keepdim=True)[0]
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Precompute reciprocals for division replacement
    // inv = 0xFFFFFFFF / divisor + 1 ensures correct floor division for idx < divisor * count
    unsigned int HW = H * W;
    unsigned int inv_HW = (0xFFFFFFFFu / HW) + 1;
    unsigned int inv_W = (0xFFFFFFFFu / W) + 1;

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W, inv_HW, inv_W);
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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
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
