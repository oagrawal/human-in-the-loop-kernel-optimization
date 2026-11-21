import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Optimized to eliminate runtime division/modulo by restructuring thread indexing.
// blockIdx.x maps to N, blockIdx.y*blockDim.x + threadIdx.x maps to spatial index.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int n = blockIdx.x;
    int spatial = blockIdx.y * blockDim.x + threadIdx.x;
    int HW = H * W;

    if (n >= N || spatial >= HW) {
        return;
    }

    // rem corresponds to the linearized spatial index (h*W + w)
    int rem = spatial;
    
    // Compute base address for (n, 0, h, w) in NCHW layout:
    // offset = n * C * H * W + h * W + w
    int base_addr = n * C * HW + rem;
    
    // Initialize min with the first channel value
    float min_val = x[base_addr];
    
    // Reduce across channels with contiguous stride access
    int channel_stride = HW;
    for (int c = 1; c < C; ++c) {
        float val = x[base_addr + c * channel_stride];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply tanh twice as per original semantics
    // Output layout is (N, 1, H, W), so index is n * 1 * HW + spatial
    out[n * HW + spatial] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int HW = H * W;
    
    // Restructured grid:
    // Dim 0: N
    // Dim 1: ceil(HW / threads)
    // This eliminates the need for division/modulo to decode indices
    dim3 blocks(N, (HW + threads - 1) / threads, 1);
    
    // Launch single fused kernel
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
