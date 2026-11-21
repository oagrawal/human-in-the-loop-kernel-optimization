import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh with shared memory tiling
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE_H 4
#define TILE_W 4
#define TILE_SIZE (TILE_H * TILE_W)
#define BLOCK_THREADS 1024

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    extern __shared__ float shared_mem[];
    
    int num_h_blocks = (H + TILE_H - 1) / TILE_H;
    int num_w_blocks = (W + TILE_W - 1) / TILE_W;
    int blocks_per_n = num_h_blocks * num_w_blocks;
    
    int n = blockIdx.x / blocks_per_n;
    int block_hw_idx = blockIdx.x % blocks_per_n;
    int block_h = block_hw_idx / num_w_blocks;
    int block_w = block_hw_idx % num_w_blocks;
    
    int tid = threadIdx.x;
    int c = tid / TILE_SIZE;
    int h = (tid / TILE_W) % TILE_H;
    int w = tid % TILE_W;
    
    int h_global = block_h * TILE_H + h;
    int w_global = block_w * TILE_W + w;
    
    if (h_global >= H || w_global >= W) return;
    
    int base_idx = n * C * H * W + h_global * W + w_global;
    int channel_stride = H * W;
    
    // Coalesced load into shared memory. 
    // Threads are mapped such that w varies fastest, then h, then c.
    // This ensures warp-coalesced global memory transactions.
    if (c < C) {
        shared_mem[c * TILE_SIZE + h * TILE_W + w] = x[base_idx + c * channel_stride];
    } else {
        shared_mem[c * TILE_SIZE + h * TILE_W + w] = 1e38f;
    }
    __syncthreads();
    
    // Reduce over channels using fast shared memory access
    float min_val = 1e38f;
    #pragma unroll
    for (int cc = 0; cc < C; ++cc) {
        float v = shared_mem[cc * TILE_SIZE + h * TILE_W + w];
        if (v < min_val) min_val = v;
    }
    
    out[n * H * W + h_global * W + w_global] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int num_h_blocks = (H + TILE_H - 1) / TILE_H;
    int num_w_blocks = (W + TILE_W - 1) / TILE_W;
    int blocks_per_n = num_h_blocks * num_w_blocks;
    int blocks = N * blocks_per_n;
    
    // Shared memory size: C * TILE_SIZE * sizeof(float)
    int shared_mem_size = C * TILE_SIZE * sizeof(float);
    
    fused_min_tanh_kernel<<<blocks, BLOCK_THREADS, shared_mem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    return out;
}
"""

# C++ wrapper source
cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

# Compile and load the custom extension
_custom_ops = load_inline(
    name='fused_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with shared memory tiling 
    to minimize global memory accesses.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
