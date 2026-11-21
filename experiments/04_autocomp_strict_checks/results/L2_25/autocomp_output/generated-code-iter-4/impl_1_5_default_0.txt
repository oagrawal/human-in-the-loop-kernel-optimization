import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Uses shared memory to cache channel tiles, minimizing global memory passes.
// Thread mapping: tx -> channel index, ty -> (N, H, W) element index.
__global__ void fused_min_tanh_nchw_kernel_opt(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int HW = H * W;
    int total_elements = N * H * W;
    
    int tx = threadIdx.x; // Maps to channel index
    int ty = threadIdx.y; // Maps to element index within block
    
    // 1D grid indexing mapped to 2D block (tx -> x, ty -> y)
    int i = blockIdx.x * blockDim.x * blockDim.y + ty * blockDim.x + tx;
    int stride = blockDim.x * blockDim.y * gridDim.x;
    
    // Shared memory tile: [channels][elements_per_block]
    // Capped at 32x32 to fit comfortably in shared memory (~4KB)
    __shared__ float smem[32][32];
    
    // Grid-stride loop over (N, H, W) elements
    for (; i < total_elements; i += stride) {
        int n = i / HW;
        int hw = i % HW;
        int base = n * C * HW + hw;
        
        // Cooperative load: each thread fetches one channel for its element into shared memory
        if (tx < C) {
            smem[tx][ty] = x[base + tx * HW];
        }
        __syncthreads();
        
        // Reduce across channels using fast shared memory
        float min_val = smem[tx][ty];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            if (smem[c][ty] < min_val) {
                min_val = smem[c][ty];
            }
        }
        
        // Apply tanh twice as per original semantics
        out[i] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int total = N * H * W;
    // 2D block configuration: 32 channels x 32 elements = 1024 threads per block
    dim3 block(32, 32);
    dim3 grid((total + block.x * block.y - 1) / (block.x * block.y));
    
    fused_min_tanh_nchw_kernel_opt<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
