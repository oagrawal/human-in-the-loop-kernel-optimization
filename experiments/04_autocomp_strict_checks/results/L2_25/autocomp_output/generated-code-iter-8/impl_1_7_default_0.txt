import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel with vectorized loads: Reads NCHW directly, reduces across C using float4, applies tanh twice.
// Vectorization reduces memory transactions by 4x for the reduction loop.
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
        
        // Vectorized reduction across channels
        int channel_stride = HW;
        int c = 1;
        
        // Use float4 for vectorized loads where possible
        // Note: Unaligned float4 loads are handled by hardware, providing speedup over scalar
        for (; c + 3 < C; c += 4) {
            float4 val = *reinterpret_cast<const float4*>(x + base_addr + c * channel_stride);
            if (val.x < min_val) min_val = val.x;
            if (val.y < min_val) min_val = val.y;
            if (val.z < min_val) min_val = val.z;
            if (val.w < min_val) min_val = val.w;
        }
        
        // Handle remainder channels
        for (; c < C; ++c) {
            float val = x[base_addr + c * channel_stride];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Apply tanh twice as per original semantics
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    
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
