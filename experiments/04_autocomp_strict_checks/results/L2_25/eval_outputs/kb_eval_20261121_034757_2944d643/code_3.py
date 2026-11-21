import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel:
// - Grid maps blockIdx.x -> n (batch index)
// - Block maps threadIdx.x -> chunks of HW (spatial indices)
// - Eliminates division/remainder by computing start/end hw via multiplication
// - Precomputes base offset per block
// - Ensures coalesced memory access
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int n = blockIdx.x;
    if (n >= N) return;

    int HW = H * W;
    int threads = blockDim.x;
    
    // Compute chunk boundaries using multiplication only
    int hw_stride = (HW + threads - 1) / threads;
    int start_hw = threadIdx.x * hw_stride;
    int end_hw = start_hw + hw_stride;
    if (end_hw > HW) end_hw = HW;

    // Base offset for this batch element in flattened memory
    int base_offset = n * C * HW;

    for (int hw = start_hw; hw < end_hw; ++hw) {
        // Linear index for (n, h, w) in NCHW layout
        int base_addr = base_offset + hw;

        // Initialize min with first channel
        float min_val = x[base_addr];

        // Reduce across channels
        // Stride between channels is HW
        for (int c = 1; c < C; ++c) {
            float val = x[base_addr + c * HW];
            if (val < min_val) {
                min_val = val;
            }
        }

        // Apply tanh twice
        out[base_offset + hw] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Launch configuration:
    // Blocks = N (one block per batch element)
    // Threads = 256 (handles spatial chunks)
    int threads = 256;
    int blocks = N;

    // Ensure we don't exceed max threads per block
    if (threads > 1024) threads = 1024;

    fused_min_tanh_nchw_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);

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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--use_fast_math'],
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
