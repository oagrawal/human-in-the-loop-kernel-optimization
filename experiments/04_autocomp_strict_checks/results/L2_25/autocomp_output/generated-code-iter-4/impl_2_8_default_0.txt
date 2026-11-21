import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized fused kernel using shared memory to cache channel slices
// directly on NCHW input without physical permutation.
__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx >= total_elements) {
        return;
    }

    // Map 1D thread index to (n, h, w)
    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    // Compute base offset for the current (n, h, w) position
    int stride_n = C * H * W;
    int base_idx = n * stride_n + h * W + w;

    // Shared memory to cache channel values for the entire block
    // Using 256 to safely handle C up to 256; threads cooperate via stride
    __shared__ float channel_vals[256];

    // Cooperative load: each thread loads one or more channels into shared memory
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        channel_vals[c] = x[base_idx + c * H * W];
    }
    __syncthreads();

    // Compute minimum across channels using fast shared memory access
    float min_val = INFINITY;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        if (channel_vals[c] < min_val) {
            min_val = channel_vals[c];
        }
    }

    // Apply tanh twice and write result
    out[idx] = tanhf(tanhf(min_val));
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
