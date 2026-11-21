import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Uses 3D grid to avoid division/modulo and ensure coalesced access.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int w = threadIdx.x + blockIdx.x * blockDim.x;
    int h = threadIdx.y + blockIdx.y * blockDim.y;
    int n = threadIdx.z + blockIdx.z * blockDim.z;

    if (w < W && h < H && n < N) {
        // Compute base address for (n, h, w) in NCHW layout:
        // x[n, c, h, w] offset = n*C*H*W + c*H*W + h*W + w
        int hw_offset = h * W + w;
        int base_addr = n * C * H * W + hw_offset;
        
        // Initialize min with the first channel value
        float min_val = x[base_addr];
        
        // Reduce across channels with contiguous stride access
        int channel_stride = H * W;
        for (int c = 1; c < C; ++c) {
            float val = x[base_addr + c * channel_stride];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Apply tanh twice as per original semantics
        out[n * H * W + hw_offset] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // Define 3D grid dimensions for coalesced access and simplified indexing
    dim3 threads(32, 4, 1); // 128 threads per block
    dim3 blocks(
        (W + threads.x - 1) / threads.x,
        (H + threads.y - 1) / threads.y,
        (N + threads.z - 1) / threads.z
    );
    
    // Launch fused kernel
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
