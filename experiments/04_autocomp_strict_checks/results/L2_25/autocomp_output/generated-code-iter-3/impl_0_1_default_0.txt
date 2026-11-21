import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int total_elements = N * H * W;
    
    // Persistent grid-stride loop: decouples thread mapping from data size
    // Ensures high SM occupancy and drastically reduces kernel launch overhead
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elements; idx += blockDim.x * gridDim.x) {
        int n = idx / (H * W);
        int rem = idx % (H * W);
        int h = rem / W;
        int w = rem % W;

        float min_val = INFINITY;
        int base_idx = n * C * H * W + h * W + w;
        int channel_stride = H * W;

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            // Vectorized load using float4 with __ldg for read-only cache optimization
            const float4* v_ptr = (const float4*)(x + base_idx + c * channel_stride);
            float4 v = __ldg(v_ptr);
            
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (w + i < W) {
                    if (v[i] < min_val) min_val = v[i];
                }
            }
        }
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x, torch::Tensor out) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    TORCH_CHECK(out.is_contiguous(), "Output tensor must be contiguous for optimized kernel");
    TORCH_CHECK(out.size(0) == N && out.size(2) == H && out.size(3) == W, "Output tensor shape mismatch");

    // Fixed block count for persistent kernel execution
    constexpr int threads = 256;
    constexpr int blocks = 128; 

    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x, torch::Tensor out);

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
    Optimized ModelNew utilizing persistent grid-stride execution, 
    pre-allocated output buffering, and vectorized memory access.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Pre-allocate output buffer to eliminate per-forward CUDA memory allocation overhead
        self.register_buffer('_out_buffer', torch.empty(1, 1, 1, 1, device='cuda'))

    def forward(self, x):
        x = self.conv(x)
        N, C, H, W = x.shape
        
        # Resize buffer only when spatial/batch dimensions change (handles dynamic shapes efficiently)
        if self._out_buffer.shape != (N, 1, H, W):
            self._out_buffer.resize_((N, 1, H, W))
            
        # Pass pre-allocated buffer to the persistent CUDA kernel
        return _custom_ops.fused_min_tanh_forward(x, self._out_buffer)


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
