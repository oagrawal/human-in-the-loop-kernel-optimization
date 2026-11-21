import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        // Map 1D thread index to (n, h, w) coordinates
        int n = idx / (H * W);
        int rem = idx % (H * W);
        int h = rem / W;
        int w = rem % W;

        // Base index for the current (n, h, w)
        int base_idx = n * C * H * W + h * W + w;
        int channel_stride = H * W;

        // Use float4 for coalesced vectorized loads
        const float4* __restrict__ x4 = (const float4*)(x + base_idx);
        int num_float4 = C / 4;
        int remainder = C % 4;

        float min_val = INFINITY;

        // Load and reduce in float4 chunks
        #pragma unroll
        for (int i = 0; i < num_float4; ++i) {
            float4 val = x4[i];
            if (val.x < min_val) min_val = val.x;
            if (val.y < min_val) min_val = val.y;
            if (val.z < min_val) min_val = val.z;
            if (val.w < min_val) min_val = val.w;
        }

        // Handle remainder channels
        const float* rem_ptr = x + base_idx + num_float4 * 4 * channel_stride;
        #pragma unroll
        for (int c = 0; c < remainder; ++c) {
            float val = rem_ptr[c * channel_stride];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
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
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with float4 vectorized loads.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Ensure tensor is contiguous for optimal memory access
        if not x.is_contiguous():
            x = x.contiguous()
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
