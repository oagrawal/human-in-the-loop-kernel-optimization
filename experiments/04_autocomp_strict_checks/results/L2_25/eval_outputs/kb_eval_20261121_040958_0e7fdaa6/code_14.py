import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int spatial_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_spatial = N * H * W;
    
    // Shared memory for coalesced channel loading: [C][BLOCK_SIZE]
    extern __shared__ float smem[];
    
    if (spatial_idx < total_spatial) {
        int n = spatial_idx / (H * W);
        int rem = spatial_idx - n * (H * W);
        int h = rem / W;
        int w = rem - h * W;
        
        int base_idx = n * C * H * W + h * W + w;
        int channel_stride = H * W;
        
        // Optimization 8: Memory Coalescing
        // Load channels into shared memory such that threads in a warp 
        // access contiguous memory locations for each channel.
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            smem[c * blockDim.x + threadIdx.x] = x[base_idx + c * channel_stride];
        }
        __syncthreads();
        
        // Compute min over channels from shared memory (fast, no global memory traffic)
        float min_val = smem[threadIdx.x];
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = smem[c * blockDim.x + threadIdx.x];
            if (val < min_val) min_val = val;
        }
        
        out[spatial_idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    // Allocate shared memory: C channels * threads floats
    int smem_size = C * threads * sizeof(float);
    
    fused_min_tanh_kernel<<<blocks, threads, smem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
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
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x
