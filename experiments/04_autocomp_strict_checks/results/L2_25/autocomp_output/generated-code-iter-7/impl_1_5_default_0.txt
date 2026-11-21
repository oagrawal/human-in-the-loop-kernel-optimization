import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// Fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Optimized with shared memory caching, coalesced access, and channel tiling.
// Handles arbitrary C, H, W, N efficiently on A100.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    constexpr int BLOCK_C = 16;
    constexpr int BLOCK_HW = 64;
    
    // Shared memory tile: Cache data for fast on-chip reduction
    __shared__ float sdata[BLOCK_C][BLOCK_HW];

    int n = blockIdx.x;
    int hw_base = blockIdx.y * BLOCK_HW;
    int hw = threadIdx.x; // Spatial index (varies fastest for coalescing)
    int c = threadIdx.y;  // Channel index within tile

    int global_hw = hw_base + hw;
    int total_hw = H * W;
    int total_c = C;
    int tiles_c = (total_c + BLOCK_C - 1) / BLOCK_C;
    
    float min_val = FLT_MAX;

    // Loop over channel tiles to handle arbitrary C
    for (int c_tile = 0; c_tile < tiles_c; ++c_tile) {
        int c_val = c_tile * BLOCK_C + c;
        
        // Load into shared memory with coalesced access
        // threadIdx.x varies fastest -> contiguous memory access for fixed c
        if (n < N && global_hw < total_hw && c_val < total_c) {
            int base_addr = n * C * total_hw + global_hw;
            sdata[c][hw] = x[base_addr + c_val * total_hw];
        } else {
            sdata[c][hw] = FLT_MAX;
        }
        __syncthreads();

        // Reduce across channels (c) for each spatial position (hw) entirely in shared memory
        #pragma unroll
        for (int ci = 0; ci < BLOCK_C; ++ci) {
            float val = sdata[ci][hw];
            if (val < min_val) {
                min_val = val;
            }
        }
        __syncthreads();
    }

    // Apply tanh twice and write to output
    // Only one thread per hw writes to avoid redundant global memory writes
    if (c == 0 && n < N && global_hw < total_hw) {
        out[n * total_hw + global_hw] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) -> linear size N*H*W
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    constexpr int BLOCK_C = 16;
    constexpr int BLOCK_HW = 64;
    
    // 3D grid: x covers N, y covers spatial tiles, z covers channel tiles
    dim3 block(BLOCK_HW, BLOCK_C);
    dim3 grid(N, (H * W + BLOCK_HW - 1) / BLOCK_HW, (C + BLOCK_C - 1) / BLOCK_C);
    
    // Launch optimized fused kernel
    fused_min_tanh_nchw_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
