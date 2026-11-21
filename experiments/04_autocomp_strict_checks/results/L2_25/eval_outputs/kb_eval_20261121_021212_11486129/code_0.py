import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_streaming_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int hw_stride = H * W;
    int total_hw = N * hw_stride;
    int warp_size = 32;
    int warp_idx = (bid * blockDim.x + tid) / warp_size;
    int thread_in_warp = (bid * blockDim.x + tid) % warp_size;
    int num_warps = (blockDim.x * gridDim.x + warp_size - 1) / warp_size;
    
    // Grid-stride loop over (N, H, W) elements
    for (int i = warp_idx; i < total_hw; i += num_warps) {
        int n = i / hw_stride;
        int hw = i % hw_stride;
        int h = hw / W;
        int w = hw % W;
        
        float min_val = x[n * C * hw_stride + h * W + w];
        int base = n * C * hw_stride + h * W + w;
        
        // Cooperative loading into shared memory for coalescing
        #pragma unroll
        for (int c = thread_in_warp; c < C; c += warp_size) {
            float val = x[base + c * hw_stride];
            sdata[c] = val;
        }
        __syncthreads();
        
        // Streaming reduction from shared memory
        #pragma unroll
        for (int c = thread_in_warp; c < C; c += warp_size) {
            if (sdata[c] < min_val) min_val = sdata[c];
        }
        
        // Warp-level streaming reduction using lock-free shuffles
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            float val = __shfl_down_sync(0xffffffff, min_val, offset);
            if (val < min_val) min_val = val;
        }
        
        // Only thread 0 in each warp writes the final result
        if (thread_in_warp == 0) {
            out[i] = tanhf(tanhf(min_val));
        }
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
    // Shared memory size: C floats, safely within A100 limits for typical channel counts
    size_t shared_mem_bytes = C * sizeof(float);
    
    fused_min_tanh_streaming_kernel<<<blocks, threads, shared_mem_bytes>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W
    );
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
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    return [16, 64, 3]
