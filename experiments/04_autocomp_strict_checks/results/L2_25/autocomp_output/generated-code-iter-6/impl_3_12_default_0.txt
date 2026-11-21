import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SPATIAL 16

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int hw = H * W;
    int total_spatial = N * hw;
    int block_spatial_start = blockIdx.x * BLOCK_SPATIAL;
    int global_spatial = block_spatial_start + threadIdx.x % BLOCK_SPATIAL;
    
    if (global_spatial >= total_spatial) return;
    
    int n = global_spatial / hw;
    int s = threadIdx.x % BLOCK_SPATIAL;
    
    extern __shared__ float shmem[];
    
    int tid = threadIdx.x;
    int c = tid / BLOCK_SPATIAL;
    
    // Load data coalesced: threads with same c and consecutive s access contiguous memory
    float val = __FLT_MAX__;
    if (c < C && s < hw) {
        int idx = n * C * hw + c * hw + block_spatial_start + s;
        val = x[idx];
    }
    
    // Write to shared memory
    shmem[c * BLOCK_SPATIAL + s] = val;
    __syncthreads();
    
    // Reduction over channels in shared memory
    float min_val = __FLT_MAX__;
    if (s < hw) {
        #pragma unroll
        for (int ch = 0; ch < C; ++ch) {
            float v = shmem[ch * BLOCK_SPATIAL + s];
            if (v < min_val) min_val = v;
        }
        out[global_spatial] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int hw = H * W;
    int total_spatial = N * hw;
    int blocks = (total_spatial + BLOCK_SPATIAL - 1) / BLOCK_SPATIAL;
    int threads = 256;
    int shmem_size = C * BLOCK_SPATIAL * sizeof(float);
    
    fused_min_tanh_kernel<<<blocks, threads, shmem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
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
