import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Register-Block Tiling with Loop Unrolling and Strided Access Optimization
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int HW = H * W;
    int total_elements = N * H * W;
    int stride = blockDim.x * gridDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop for safety and optimal occupancy
    for (int i = idx; i < total_elements; i += stride) {
        // Compute base address for (n, h, w) in NCHW layout
        int n = i / HW;
        int hw = i % HW;
        int base_addr = n * C * HW + hw;
        
        // Register-block tiling: initialize accumulator in register
        float min_val = x[base_addr];
        
        // Loop unrolling + register accumulation to expose ILP and hide memory latency
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            // Strided access optimized by __restrict__ and compiler address arithmetic
            float val = x[base_addr + c * HW];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Apply tanh twice as per original semantics
        out[i] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Optimal block size: multiple of 32 for A100 SM scheduling
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    
    // Align block count to multiples of 32 for maximum SM occupancy
    blocks = (blocks + 31) / 32 * 32;
    
    // Launch optimized kernel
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
