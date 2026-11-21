import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Map block indices to spatial dimensions
    int n = blockIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.z * blockDim.x + threadIdx.x;
    
    // Boundary check
    if (h >= H || w >= W) return;
    
    // Base memory index for (n, h, w) in NCHW layout
    int base_idx = n * C * H * W + h * W + w;
    int channel_stride = H * W;
    
    // Shared memory buffer: holds one channel slice per warp thread
    extern __shared__ float s_data[];
    
    // Initialize min_val with the first channel
    float min_val = x[base_idx];
    
    // Process channels in chunks of 32 (one warp)
    for (int c = 0; c < C; c += 32) {
        int warp_idx = c + threadIdx.x;
        
        // Coalesced load into shared memory. Threads with warp_idx >= C load a neutral value.
        s_data[threadIdx.x] = (warp_idx < C) ? x[base_idx + warp_idx * channel_stride] : 1e38f;
        __syncthreads();
        
        // Warp-level reduction to find minimum within this chunk
        float chunk_min = s_data[threadIdx.x];
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            float val = __shfl_down_sync(0xFFFFFFFF, chunk_min, offset);
            if (val < chunk_min) chunk_min = val;
        }
        
        // Broadcast the chunk minimum back to all threads in the warp
        float chunk_min_val = __shfl_sync(0xFFFFFFFF, chunk_min, 0);
        if (chunk_min_val < min_val) min_val = chunk_min_val;
        
        __syncthreads(); // Ensure shared memory is ready for the next chunk
    }
    
    // Apply double tanh using fast math approximation
    out[base_idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    // 2D block configuration: 32x32 threads per block
    dim3 block(32, 32);
    // Grid covers N batches, and tiles H and W dimensions
    dim3 grid(N, (H + block.y - 1) / block.y, (W + block.x - 1) / block.x);
    
    // Shared memory size: 32 floats per block
    size_t shared_mem_size = 32 * sizeof(float);
    
    fused_min_tanh_kernel<<<grid, block, shared_mem_size>>>(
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
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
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
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
