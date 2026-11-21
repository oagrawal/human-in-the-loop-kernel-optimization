import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel using warp-cooperative reduction for optimal coalescing.
// Each warp (32 threads) processes one (n, h, w) location.
// threadIdx.x maps to the channel dimension C.
// Uses __shfl_down_sync for register-only reduction, eliminating loops and sync overhead.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    
    if (idx < total_elements) {
        int HW = H * W;
        int n = idx / HW;
        int rem = idx % HW;
        int base_addr = n * C * HW + rem;
        
        // Initialize with a large value
        float val = 1e38f;
        
        // Each thread loads one channel value if within bounds
        if (threadIdx.x < C) {
            val = x[base_addr + threadIdx.x * HW];
        }
        
        // Warp-level min reduction across registers
        // C is 16, warp size is 32. Tree reduction completes in log2(16) = 4 steps.
        for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFF, val, mask);
            if (other < val) {
                val = other;
            }
        }
        
        // Thread 0 of the warp writes the final reduced value and applies tanh twice
        if (threadIdx.x == 0) {
            out[idx] = tanhf(tanhf(val));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Use 32 threads per block to align with warp-cooperative reduction
    int threads = 32;
    int total_HW = N * H * W;
    int blocks = (total_HW + threads - 1) / threads;
    
    // Launch fused kernel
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
