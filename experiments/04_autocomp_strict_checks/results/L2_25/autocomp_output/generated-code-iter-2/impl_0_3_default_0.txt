import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// Kernel to permute NCHW to NHWC
__global__ void permute_nhwc_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Map 1D index to (n, c, h, w) for NCHW
        int n = idx / (C * H * W);
        int rem = idx % (C * H * W);
        int c = rem / (H * W);
        rem = rem % (H * W);
        int h = rem / W;
        int w = rem % W;

        // Map to (n, h, w, c) for NHWC
        int new_idx = ((n * H + h) * W + w) * C + c;
        out[new_idx] = x[idx];
    }
}

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        int n = idx / (H * W);
        int rem = idx % (H * W);
        int h = rem / W;
        int w = rem % W;

        // Base index in NHWC: (n, h, w, 0)
        int base_idx = ((n * H + h) * W + w) * C;

        // Compute minimum across channels with contiguous access
        float min_val = x[base_idx];
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c];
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
    
    // Allocate output for min operation: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Allocate temporary buffer for NHWC layout
    auto x_nhwc = torch::empty({N, H, W, C}, x.options());

    int threads = 256;
    int blocks_perm = (N * C * H * W + threads - 1) / threads;
    int blocks_min = (N * H * W + threads - 1) / threads;

    // Launch permutation kernel
    permute_nhwc_kernel<<<blocks_perm, threads>>>(x.data_ptr<float>(), x_nhwc.data_ptr<float>(), N, C, H, W);
    
    // Launch fused min+tanh kernel on NHWC data
    fused_min_tanh_kernel<<<blocks_min, threads>>>(x_nhwc.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
