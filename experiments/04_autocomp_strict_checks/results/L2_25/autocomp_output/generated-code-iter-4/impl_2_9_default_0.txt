import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int total_spatial = N * H * W;
    int threads_per_block = blockDim.x;
    int blocks_per_grid = gridDim.x;

    // Grid-stride loop: each thread processes one or more spatial positions
    for (int idx = blockIdx.x * threads_per_block + threadIdx.x; idx < total_spatial; idx += blocks_per_grid * threads_per_block) {
        int n = idx / (H * W);
        int rem = idx % (H * W);
        int h = rem / W;
        int w = rem % W;

        int stride_n = C * H * W;
        int stride_c = H * W;
        int stride_h = W;
        int base_idx = n * stride_n + h * stride_h + w;

        float min_val = FLT_MAX;
        int tid = threadIdx.x; // 0 to 255

        // Optimization 3: Coalesce global memory accesses
        // Each thread in a warp loads one channel value. This aligns memory 
        // requests with warp boundaries, maximizing L2 cache coalescing and 
        // ensuring each channel is read exactly once per warp.
        if (tid < C) {
            min_val = x[base_idx + tid * stride_c];
        }

        // Warp-shuffle reduction for minimum across channels
        // Operates entirely in registers, eliminating global memory traffic for reduction
        for (int offset = 16; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xFFFFFFFF, min_val, offset);
            if (other < min_val) {
                min_val = other;
            }
        }

        // Thread 0 of each warp writes the final result
        if (tid == 0) {
            out[idx] = tanhf(tanhf(min_val));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int total_spatial = N * H * W;
    int threads = 256;
    int blocks = (total_spatial + threads - 1) / threads;

    // Launch optimized kernel
    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
