import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized for Memory Coalescing:
// Threads are mapped such that 'w' varies fastest, ensuring contiguous 
// memory access within each warp for every channel iteration.
// #pragma unroll enables instruction pipelining and load/store overlap.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    int HW = H * W;

    if (idx < total_elements) {
        // Explicit coordinate decomposition ensures 'w' is the fastest-varying index
        int w = idx % W;
        int h = (idx / W) % H;
        int n = idx / HW;
        
        // Base address for (n, h, w) in NCHW layout
        int base_addr = n * C * HW + h * W + w;
        
        float min_val = __FLT_MAX__;
        
        // Unrolled channel reduction with coalesced access pattern
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            // __ldg() routes to read-only cache, optimizing strided channel access
            // while w-variation guarantees warp-level memory coalescing
            float val = __ldg(&x[base_addr + c * HW]);
            if (val < min_val) {
                min_val = val;
            }
        }
        
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Ensure input is contiguous for optimal coalescing
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous for coalesced memory access");
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    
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
