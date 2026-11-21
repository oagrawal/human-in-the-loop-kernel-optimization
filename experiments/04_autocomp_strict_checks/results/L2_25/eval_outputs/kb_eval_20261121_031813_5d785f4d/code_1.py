import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh
# Optimized for coalesced memory access by expecting (N, H, W, C) layout
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        // Map 1D thread index to (n, h, w) coordinates
        int n = idx / (H * W);
        int rem = idx % (H * W);
        int h = rem / W;
        int w = rem % W;

        // Base index for (n, h, w) in transposed layout (N, H, W, C)
        // Strides: H*W*C, W*C, C, 1
        int base_idx = n * H * W * C + h * W * C + w * C;

        // Compute minimum across channels. 
        // Channels are now contiguous, enabling coalesced global memory reads.
        float min_val = x[base_idx];
        
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice using fast FP32 approximation
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) matches torch.min(..., dim=1, keepdim=True)[0]
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    // x is expected to be (N, H, W, C) after transpose in Python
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
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with coalesced memory access.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        
        # Transpose to (N, H, W, C) so that channel values for a fixed (n, h, w) 
        # are contiguous in memory. This enables coalesced global memory reads 
        # and drastically reduces cache line traffic.
        x = x.permute(0, 2, 3, 1).contiguous()
        
        # Call fused kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
