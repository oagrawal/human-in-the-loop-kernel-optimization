import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel: Uses 3D grid/2D block to guarantee coalesced global memory accesses.
// Threads in a warp access contiguous W coordinates, merging memory transactions.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.z;
    
    if (h >= H || w >= W) return;
    
    // Linear index for output tensor (N, 1, H, W)
    int idx = n * H * W + h * W + w;
    
    // Base address in NCHW layout for (n, 0, h, w)
    int base_addr = n * C * H * W + h * W + w;
    int channel_stride = H * W;
    
    // Load first channel value
    float min_val = x[base_addr];
    
    // Reduce across channels. Access pattern is now fully coalesced per warp.
    #pragma unroll
    for (int c = 1; c < C; ++c) {
        float val = x[base_addr + c * channel_stride];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply tanh twice
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Optimized block and grid dimensions for coalesced accesses
    dim3 threads(32, 8); // 256 threads per block
    dim3 blocks((W + threads.x - 1) / threads.x, 
                (H + threads.y - 1) / threads.y, 
                N);
                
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
