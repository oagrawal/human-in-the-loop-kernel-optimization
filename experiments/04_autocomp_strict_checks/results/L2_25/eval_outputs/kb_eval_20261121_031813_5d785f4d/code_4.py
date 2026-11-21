import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Reads NCHW directly, reduces across C using warp shuffles, applies tanh twice.
// Replaces sequential loop reduction with parallel warp-level primitives for lower latency.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        int HW = H * W;
        int n = idx / HW;
        int rem = idx % HW;
        
        // Compute base address for (n, h, w) in NCHW layout
        int base_addr = n * C * HW + rem;
        
        // Initialize min with the first channel value
        float min_val = x[base_addr];
        
        // Each thread loads its corresponding channel value if within C
        if (threadIdx.x < C) {
            min_val = x[base_addr + threadIdx.x * HW];
        }
        
        // Warp-level reduction using shuffle-down primitives
        // Only threads 0 to C-1 participate; mask restricts shuffle scope
        unsigned int mask = (1 << C) - 1;
        for (int offset = C / 2; offset > 0; offset >>= 1) {
            float val = __shfl_down_sync(mask, min_val, offset);
            if (threadIdx.x < offset) {
                if (val < min_val) {
                    min_val = val;
                }
            }
        }
        
        // Thread 0 writes the final reduced value with double tanh
        if (threadIdx.x == 0) {
            out[idx] = tanhf(tanhf(min_val));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) -> linear size N*H*W
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Use warp size (32) for block dimension to maximize warp-level primitive efficiency
    int threads = 32;
    int blocks = (N * H * W + threads - 1) / threads;
    
    // Launch single fused kernel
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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--use_fast_math'],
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
