import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel: Vectorized float4 loads + shared memory tiling
// Eliminates strided global memory access and reduces instruction overhead
__global__ void fused_min_tanh_nchw_optimized_kernel(
    const float* __restrict__ x, 
    float* __restrict__ out, 
    int N, int C, int H, int W) 
{
    const int HW = H * W;
    const int BLOCK_SIZE = 256;
    const int TOTAL_OUT = N * HW;
    
    // Shared memory tile: shmem[C][BLOCK_SIZE]
    // 16 channels * 256 threads * 4 bytes = 16KB, well within A100 limits
    __shared__ float shmem[16][BLOCK_SIZE];
    
    int tid = threadIdx.x;
    int n = blockIdx.x;
    
    int grid_stride = gridDim.x;
    
    for (int global_n = n; global_n < N; global_n += grid_stride) {
        int base_n_offset = global_n * C * HW;
        
        // Vectorized load using float4
        // 64 threads load 4 contiguous spatial elements per channel
        // This ensures coalesced global memory transactions and 4x instruction reduction
        if (tid < BLOCK_SIZE / 4) {
            int k = tid;
            for (int c = 0; c < C; ++c) {
                // Pointers are 16-byte aligned due to NCHW layout and HW being a multiple of 4
                const float4* ptr = (const float4*)(x + base_n_offset + c * HW + k * 4);
                float4 val = __ldg(ptr);
                shmem[c][k * 4 + 0] = val.x;
                shmem[c][k * 4 + 1] = val.y;
                shmem[c][k * 4 + 2] = val.z;
                shmem[c][k * 4 + 3] = val.w;
            }
        }
        __syncthreads();
        
        // Reduction across channels using low-latency shared memory
        float min_val = shmem[0][tid];
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = shmem[c][tid];
            if (val < min_val) min_val = val;
        }
        
        // Write output and apply double tanh
        int out_idx = global_n * HW + tid;
        if (out_idx < TOTAL_OUT) {
            out[out_idx] = tanhf(tanhf(min_val));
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
    
    int threads = 256;
    int blocks = N; // One block per batch element
    
    fused_min_tanh_nchw_optimized_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        out.data_ptr<float>(), 
        N, C, H, W
    );
    
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA Optimized)");
}
"""

_custom_ops = load_inline(
    name='fused_min_tanh_opt',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '-use_fast_math'],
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
