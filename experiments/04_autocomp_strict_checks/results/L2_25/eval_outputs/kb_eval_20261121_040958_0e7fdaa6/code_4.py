import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimized Fused Kernel: Applies Memory Coalescing by mapping W to threads.
// This ensures adjacent threads in a warp access contiguous memory addresses,
// maximizing global memory throughput.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Map dimensions to CUDA execution hierarchy for coalesced access:
    // blockIdx.x -> h, blockIdx.y -> n, threadIdx.x -> w
    int h = blockIdx.x;
    int n = blockIdx.y;
    int w = threadIdx.x;
    
    if (w < W && h < H && n < N) {
        // Base address for (n, c=0, h, w)
        // Layout: NCHW -> offset = n*(C*H*W) + c*(H*W) + h*W + w
        int base_addr = n * C * H * W + h * W + w;
        int channel_stride = H * W;
        
        // Initialize min with the first channel value
        float min_val = x[base_addr];
        
        // Reduce across channels. Loop is unrolled by compiler for small C.
        // Access pattern remains coalesced across threads for each c iteration.
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_addr + c * channel_stride];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Apply tanh twice as per original semantics
        out[n * H * W + h * W + w] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x, torch::Tensor out) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Launch configuration optimized for W-dimension coalescing
    // Cap threads at 1024 to comply with hardware limits, adjust blocks accordingly
    int threads_per_block = (W > 1024) ? 1024 : W;
    dim3 threads(threads_per_block);
    dim3 blocks(H, N);
    
    fused_min_tanh_nchw_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
        # Pre-allocate output tensor buffer to avoid repeated allocation overhead
        self.register_buffer('out_buffer', torch.empty(0))

    def forward(self, x):
        x = self.conv(x)
        N, C, H, W = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        
        # Reuse or allocate output buffer if dimensions change
        if self.out_buffer.numel() == 0 or self.out_buffer.shape != (N, 1, H, W):
            self.out_buffer = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
            
        _custom_ops.fused_min_tanh_forward(x, self.out_buffer)
        return self.out_buffer

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
