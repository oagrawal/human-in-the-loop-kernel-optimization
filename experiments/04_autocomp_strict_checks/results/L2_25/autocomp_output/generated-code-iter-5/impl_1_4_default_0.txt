import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel using shared memory for tiled reduction across C.
// Reduces serial dependency and maximizes parallelism.
__global__ void optimized_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Shared memory for tiled reduction. 
    // Size: C channels * blockDim.x threads. 
    // Using a fixed max C for simplicity; for variable C, use extern __shared__ or dynamic allocation.
    // Here we assume C <= 128 for shared memory limits. If C is larger, adjust block size or use multiple passes.
    extern __shared__ float sdata[];
    
    // Block handles a chunk of N*H*W elements.
    // Each thread in the block handles one element (n, h, w).
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    
    if (idx >= total_elements) return;
    
    int HW = H * W;
    int n = idx / HW;
    int rem = idx % HW;
    
    // Base address for this (n, h, w) in NCHW: n*C*HW + rem
    int base_addr = n * C * HW + rem;
    
    // Load data into shared memory for parallel reduction across C.
    // Each thread loads C values into sdata[threadIdx.x * C + c].
    // This ensures coalesced global reads if we organize the loop correctly.
    // However, since C is the reduction dim, we can load one value per iteration.
    // To coalesce, we need threads to access contiguous memory.
    // With stride HW, and W large, threads in warp access contiguous w, so base_addr varies by 1.
    // This is already coalesced. We just move the loop to shared memory.
    
    // Load all C values for this thread into shared memory.
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sdata[threadIdx.x * C + c] = x[base_addr + c * HW];
    }
    __syncthreads();
    
    // Parallel reduction across C using warp shuffles.
    // We reduce sdata[threadIdx.x * C + c] for all c.
    // Since C is small, we can do a simple loop with warp reduction.
    float min_val = sdata[threadIdx.x * C + 0];
    for (int c = 1; c < C; ++c) {
        float val = sdata[threadIdx.x * C + c];
        if (val < min_val) min_val = val;
    }
    
    // Apply tanh twice
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor optimized_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int total_elements = N * H * W;
    int blocks = (total_elements + threads - 1) / threads;
    
    // Shared memory size: C * threads floats.
    // For C=16, threads=256 -> 16*256*4 = 16KB. Safe.
    size_t smem_size = C * threads * sizeof(float);
    
    optimized_min_tanh_nchw_kernel<<<blocks, threads, smem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor optimized_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("optimized_min_tanh_forward", &optimized_min_tanh_forward, "Optimized min across channels and double tanh (CUDA)");
}
"""

_custom_ops = load_inline(
    name='optimized_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--use_fast_math', '-arch=sm_80'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = _custom_ops.optimized_min_tanh_forward(x)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
