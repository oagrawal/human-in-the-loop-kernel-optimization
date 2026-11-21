import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int total_spatial = N * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total_spatial; i += stride) {
        int n = i / (H * W);
        int rem = i % (H * W);
        int h = rem / W;
        int w = rem % W;

        // Base offset for the current (n, h, w) across all channels
        int base_idx = n * C * H * W + h * W + w;
        int stride_c = H * W;

        float min_val = 1e38f; // Initialize to a large value
        
        // Coalesced load: threads in a warp handle consecutive channels
        if (threadIdx.x < C) {
            min_val = x[base_idx + threadIdx.x * stride_c];
        }
        
        // Warp-level parallel reduction for minimum using shuffle intrinsics
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float val = __shfl_down_sync(0xFFFFFFFF, min_val, offset);
            min_val = fminf(min_val, val);
        }
        
        // Thread 0 in each warp writes the final result
        if (threadIdx.x == 0) {
            out[i] = tanhf(tanhf(min_val));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Use warp size (32) for optimal shuffle operations and coalesced access
    int threads = 32;
    int blocks = (N * H * W + threads - 1) / threads;
    
    // Cap block count to prevent excessive launch overhead while grid-stride loop handles full coverage
    if (blocks > 65535) blocks = 65535;
    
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
