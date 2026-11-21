import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// Optimized kernel: Coalesced global memory access with 3D grid and grid-stride loops
__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Map threadIdx.x to W dimension to guarantee coalesced access across spatial width
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W) return;

    // Grid-stride loops for H and N dimensions
    int h_stride = gridDim.y; // blockDim.y is 1
    int n_stride = gridDim.z; // blockDim.z is 1

    for (int n = blockIdx.z; n < N; n += n_stride) {
        for (int h = blockIdx.y; h < H; h += h_stride) {
            // Compute base memory offset for (n, h, w)
            int base_idx = n * C * H * W + h * W + w;
            
            // Initialize min_val with channel 0
            float min_val = x[base_idx];
            
            // Scan remaining channels with unrolled loop for coalesced access
            #pragma unroll
            for (int c = 1; c < C; ++c) {
                float val = x[base_idx + c * H * W];
                if (val < min_val) min_val = val;
            }

            // Apply tanh twice and write to output
            out[base_idx] = tanhf(tanhf(min_val));
        }
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Optimal block size: multiple of warp size (32) for coalescing
    int threads = 32;
    
    // 3D grid configuration to align with memory layout and reduce launch overhead
    dim3 blocks((W + threads - 1) / threads, H, N);
    dim3 threads_config(threads, 1, 1);

    // Launch optimized kernel
    fused_min_tanh_kernel<<<blocks, threads_config>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
