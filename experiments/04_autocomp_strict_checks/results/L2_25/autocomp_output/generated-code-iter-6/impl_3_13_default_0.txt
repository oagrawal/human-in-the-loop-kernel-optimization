import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused min over channels + double tanh with shared memory caching
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx >= total_elements) return;

    // Map 1D thread index to (n, h, w) coordinates
    int hw = H * W;
    int n = idx / hw;
    int rem = idx - n * hw;
    int h = rem / W;
    int w = rem - h * W;

    // Shared memory allocation: each thread caches its C channel values
    extern __shared__ float sdata[];
    float* thread_vals = sdata + threadIdx.x * C;

    int base = n * C * hw + h * W + w;
    int channel_stride = hw;

    // Load channels into shared memory. 
    // Coalesced: adjacent threads in a warp access consecutive 'w' indices for the same 'c'.
    for (int c = 0; c < C; ++c) {
        thread_vals[c] = x[base + c * channel_stride];
    }
    __syncthreads();

    // Compute minimum across channels using shared memory data
    float min_val = thread_vals[0];
    for (int c = 1; c < C; ++c) {
        if (thread_vals[c] < min_val) min_val = thread_vals[c];
    }

    // Apply tanh twice as in the original code
    out[idx] = tanhf(tanhf(min_val));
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

    // Dynamically size shared memory: 256 threads * C channels * 4 bytes
    size_t shared_mem_size = threads * C * sizeof(float);
    
    fused_min_tanh_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W
    );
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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with shared memory caching.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
