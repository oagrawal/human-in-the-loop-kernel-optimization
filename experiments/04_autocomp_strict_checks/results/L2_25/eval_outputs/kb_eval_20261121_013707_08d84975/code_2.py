import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Direct 3D coordinate mapping eliminates division/modulo overhead
    int w = threadIdx.x;
    int h = threadIdx.y;
    int n = blockIdx.z;
    int n_stride = gridDim.z;

    // Grid-stride loop over batch dimension for scalability
    for (int n_idx = n; n_idx < N; n_idx += n_stride) {
        // Base index for current (n, h, w) position
        int base_hw = n_idx * C * H * W + h * W + w;
        
        // Initialize minimum with the first channel
        float min_val = x[base_hw];

        // Unrolled channel reduction for instruction-level parallelism
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_hw + c * H * W];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice (FP32 optimized via tanhf)
        out[n_idx * H * W + h * W + w] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Optimized launch configuration:
    // - 32 threads in x (warp-aligned), 8 in y -> 256 threads/block
    // - Blocks cover (W, H, N) dimensions efficiently
    dim3 threads(32, 8, 1);
    dim3 blocks((W + 31) / 32, (H + 7) / 8, (N + 255) / 256);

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
