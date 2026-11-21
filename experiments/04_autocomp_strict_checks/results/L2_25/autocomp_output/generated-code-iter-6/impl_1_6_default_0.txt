import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Optimized with 3D grid to eliminate div/mod, coalesced access, and branchless reduction.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Compute coordinates directly from thread/block indices to avoid div/mod
    // W is mapped to threadIdx.x for coalesced access
    int w = threadIdx.x;
    // H is mapped to blockIdx.x * blockDim.y + threadIdx.y
    int h = blockIdx.x * blockDim.y + threadIdx.y;
    // N is mapped to blockIdx.y * blockDim.z + threadIdx.z
    int n = blockIdx.y * blockDim.z + threadIdx.z;
    
    // Boundary check
    if (n >= N || h >= H || w >= W) return;
    
    // Compute linear index and base address
    int idx = n * H * W + h * W + w;
    int base_addr = n * C * H * W + h * W + w;
    int channel_stride = H * W;
    
    // Initialize min with the first channel value
    float min_val = x[base_addr];
    
    // Reduce across channels using branchless fminf and unrolled loop
    #pragma unroll
    for (int c = 1; c < C; ++c) {
        float val = x[base_addr + c * channel_stride];
        min_val = fminf(min_val, val);
    }
    
    // Apply tanh twice as per original semantics
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Define 3D block and grid dimensions for coalesced access and index optimization
    // Threads: W in x, 8 in y, 8 in z
    // Blocks: ceil(H/threads.y) in x, ceil(N/threads.z) in y
    // This ensures w maps to threadIdx.x, h maps to blockIdx.x/threadIdx.y, n maps to blockIdx.y/threadIdx.z
    dim3 threads(W, 8, 8);
    dim3 blocks((H + threads.y - 1) / threads.y, 
                (N + threads.z - 1) / threads.z, 
                1);
    
    // Launch kernel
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
