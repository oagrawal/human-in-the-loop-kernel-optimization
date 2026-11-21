import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh using warp shuffles
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int s = blockIdx.x;
    int total_spatial = N * H * W;
    
    if (s < total_spatial) {
        int base_idx = s * C;
        float val = FLT_MAX;
        int c = threadIdx.x;
        
        // Each thread loads one channel value
        if (c < C) {
            val = x[base_idx + c];
        }
        
        // Intra-warp reduction using shuffle primitives
        // Logarithmic reduction across lanes within each 32-thread warp
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFF, val, d);
            if (c < d && c + d < C) {
                val = min(val, other);
            }
        }
        
        // Inter-warp reduction via shared memory
        __shared__ float warp_min[2];
        if (threadIdx.x < 32) {
            warp_min[threadIdx.x / 32] = val;
        }
        __syncthreads();
        
        // Thread 0 computes final minimum and applies tanh
        if (threadIdx.x == 0) {
            float res = warp_min[0];
            if (C > 32) res = min(res, warp_min[1]);
            out[s] = tanhf(tanhf(res));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // 64 threads per block: 2 warps cover up to C=64 channels efficiently
    int threads = 64;
    int blocks = N * H * W;
    
    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code.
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
