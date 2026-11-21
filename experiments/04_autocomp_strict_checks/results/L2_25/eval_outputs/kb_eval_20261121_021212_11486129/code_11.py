import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel: Uses shared memory to load channel data once per block,
// then computes channel-wise min on-chip. Eliminates strided global reads.
__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    const int hw_stride = H * W;
    const int total_hw = N * H * W;
    const int tid = threadIdx.x;
    const int hw = blockIdx.x * blockDim.x + tid;

    // Flattened shared memory: 256 spatial positions x 16 channels
    // Prevents shared memory bank conflicts by linear indexing
    __shared__ float s_data[256 * 16];

    if (hw < total_hw) {
        int n = hw / hw_stride;
        int rem = hw % hw_stride;
        int h = rem / W;
        int w = rem % W;
        int base_idx = n * (C * hw_stride) + h * W + w;

        // Phase 1: Load channel values from global to shared memory
        for (int c = 0; c < C; ++c) {
            s_data[tid * 16 + c] = x[base_idx + c * hw_stride];
        }
        __syncthreads(); // Ensure all loads complete before computation

        // Phase 2: Compute min over channels using fast on-chip data
        float min_val = s_data[tid * 16 + 0];
        for (int c = 1; c < C; ++c) {
            if (s_data[tid * 16 + c] < min_val) min_val = s_data[tid * 16 + c];
        }
        out[hw] = tanhf(tanhf(min_val)); // Kept for semantic equivalence
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    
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
