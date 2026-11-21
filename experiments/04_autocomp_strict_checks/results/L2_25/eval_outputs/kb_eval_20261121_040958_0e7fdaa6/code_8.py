import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Uses __restrict__, __launch_bounds__, and coalesced memory access patterns.
__global__ void __launch_bounds__(256) fused_min_tanh_nchw_kernel(
    const float* __restrict__ x, 
    float* __restrict__ out, 
    int N, int C, int H, int W) 
{
    const int HW = H * W;
    const int total_elements = N * HW;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Efficient index decomposition
        const int n = idx / HW;
        const int hw = idx % HW;
        
        // Base address for channel 0: n*C*HW + hw
        const int base_addr = n * C * HW + hw;
        
        // Load first channel value
        float min_val = x[base_addr];
        
        // Channel reduction loop
        // Compiler auto-unrolls with -O3, eliminating branch overhead and enabling ILP
        for (int c = 1; c < C; ++c) {
            float val = x[base_addr + c * HW];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Fused double tanh activation
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    const int threads = 256;
    const int blocks = (N * H * W + threads - 1) / threads;
    
    fused_min_tanh_nchw_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

_custom_ops = load_inline(
    name='fused_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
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
