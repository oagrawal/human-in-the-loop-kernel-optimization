import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Block dimensions optimized for A100 occupancy and coalesced access
    constexpr int BLOCK_C = 32;
    constexpr int BLOCK_HW = 32;
    
    // Shared memory tile: 32 channels x 32 spatial positions (4 KB)
    __shared__ float smem[BLOCK_C * BLOCK_HW];

    // Map block index to (n, hw_tile)
    int blocks_per_n = (H * W + BLOCK_HW - 1) / BLOCK_HW;
    int n = blockIdx.x / blocks_per_n;
    int block_hw_idx = blockIdx.x % blocks_per_n;
    int hw_start = block_hw_idx * BLOCK_HW;

    // Thread mapping: y_idx = channel offset, x_idx = spatial offset
    int tid = threadIdx.x;
    int x_idx = tid % BLOCK_HW;
    int y_idx = tid / BLOCK_C;

    int global_hw_idx = hw_start + x_idx;
    if (global_hw_idx >= H * W) return;

    // Base memory offset for the current (n, h, w) position
    int64_t base_offset = n * C * H * W + global_hw_idx;

    float min_val = 1e38f;
    int c_tile = 0;

    // Tile across the channel dimension to utilize shared memory
    while (c_tile < C) {
        // Load tile into shared memory
        // Coalesced access: within a warp, y_idx is constant while x_idx varies contiguously
        if (c_tile + y_idx < C) {
            smem[y_idx * BLOCK_HW + x_idx] = x[base_offset + (c_tile + y_idx) * H * W];
        } else {
            smem[y_idx * BLOCK_HW + x_idx] = 1e38f;
        }
        __syncthreads();

        // Compute minimum over the loaded channel tile
        #pragma unroll
        for (int c = 0; c < BLOCK_C && c_tile + c < C; ++c) {
            float val = smem[c * BLOCK_HW + x_idx];
            if (val < min_val) min_val = val;
        }
        c_tile += BLOCK_C;
    }

    out[n * H * W + global_hw_idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty({N, 1, H, W}, x.options());

    int blocks_per_n = (H * W + 31) / 32;
    int blocks = N * blocks_per_n;

    fused_min_tanh_kernel<<<blocks, 1024>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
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
    Tanh, and another Tanh using custom CUDA code with shared memory tiling and coalesced access.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replaced sequential torch.min + tanh + tanh with fused, shared-memory tiled CUDA kernel
        x = _custom_ops.fused_min_tanh_forward(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
