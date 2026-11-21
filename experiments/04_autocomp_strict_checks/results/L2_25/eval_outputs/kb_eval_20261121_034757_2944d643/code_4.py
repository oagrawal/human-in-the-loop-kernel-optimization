import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized kernel using shared memory for memory coalescing and reduced global memory traffic
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int MAX_C = 64; // Support up to 64 channels safely

    // Shared memory: one thread holds one channel value for its output element
    // Layout: smem[thread_idx][channel_idx]
    __shared__ float smem[BLOCK_SIZE][MAX_C];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    int HW = H * W;

    if (idx < total_elements) {
        int n = idx / HW;
        int rem = idx % HW;
        int base_addr = n * C * HW + rem;

        // Load all channels into shared memory with coalesced global loads
        // Threads in a warp access consecutive base_addr, ensuring coalescing
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            smem[threadIdx.x][c] = x[base_addr + c * HW];
        }

        __syncthreads();

        // Reduce across channels in shared memory
        float min_val = smem[threadIdx.x][0];
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = smem[threadIdx.x][c];
            if (val < min_val) {
                min_val = val;
            }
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

    // Output shape: (N, 1, H, W) -> linear size N*H*W
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    // Launch optimized kernel
    fused_min_tanh_nchw_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);

    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA Optimized)");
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
