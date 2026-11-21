import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// Optimized kernel using shared memory and warp-level primitives for efficient reduction
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int warp_idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane_idx = threadIdx.x % 32;
    
    int total_warps = (N * H * W + (blockDim.x / 32) - 1) / (blockDim.x / 32);
    if (warp_idx >= total_warps) return;
    
    int HW = H * W;
    int pos = warp_idx;
    int n = pos / HW;
    int rem = pos % HW;
    
    int base = n * C * HW + rem;
    
    // Shared memory for channel values for this warp
    extern __shared__ float sdata[];
    float* channel_vals = sdata;
    
    // Load channel values into shared memory
    for (int c = lane_idx; c < C; c += 32) {
        channel_vals[c] = x[base + c * HW];
    }
    __syncthreads();
    
    // Reduce across channels using warp shuffle primitives
    float min_val = FLT_MAX;
    for (int c = 0; c < C; ++c) {
        float val = channel_vals[c];
        for (int offset = 16; offset > 0; offset /= 2) {
            float other = __shfl_down_sync(0xFFFFFFFF, val, offset);
            if (other < val) val = other;
        }
        if (lane_idx == 0 && val < min_val) {
            min_val = val;
        }
    }
    min_val = __shfl_sync(0xFFFFFFFF, min_val, 0);
    
    if (lane_idx == 0) {
        out[pos] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + 7) / 8;
    
    size_t shared_mem_size = C * sizeof(float);
    fused_min_tanh_nchw_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W
    );
    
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
