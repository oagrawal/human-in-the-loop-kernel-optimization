import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cfloat>

// Optimized kernel: Restructures channel reduction using shared memory and warp-level primitives.
// Each block handles one (n, h, w) element. Threads load channels into shared memory,
// then perform a streaming reduction across C using warp shuffles.
__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;
    int c = threadIdx.x;
    
    // Bounds check
    if (n >= N || h >= H || w >= W) return;
    
    int hw_stride = H * W;
    int base_idx = n * (C * hw_stride) + h * W + w;
    
    extern __shared__ float s_data[];
    
    // Streaming load: one pass over global memory per spatial element
    if (c < C) {
        s_data[c] = x[base_idx + c * hw_stride];
    } else {
        s_data[c] = FLT_MAX;
    }
    __syncthreads();
    
    // Block-level reduction down to one warp
    for (int mask = blockDim.x / 2; mask >= 32; mask >>= 1) {
        if (c < mask) {
            float val = s_data[c + mask];
            if (c + mask < C) {
                s_data[c] = fminf(s_data[c], val);
            }
        }
        __syncthreads();
    }
    
    // Final warp reduction using shuffle primitives
    if (c < 32) {
        for (int mask = 16; mask > 0; mask >>= 1) {
            float val = __shfl_down_sync(0xFFFFFFFF, s_data[c], mask);
            if (c + mask < C) {
                s_data[c] = fminf(s_data[c], val);
            }
        }
    }
    __syncthreads(); // Ensure all warps complete before writing to global memory
    
    if (c == 0) {
        out[base_idx] = tanhf(tanhf(s_data[0]));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // 3D grid: each block handles one (n, h, w)
    dim3 grid(N, H, W);
    dim3 block(256);
    
    // Launch with dynamic shared memory sized to C floats
    fused_min_tanh_kernel<<<grid, block, C * sizeof(float)>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
