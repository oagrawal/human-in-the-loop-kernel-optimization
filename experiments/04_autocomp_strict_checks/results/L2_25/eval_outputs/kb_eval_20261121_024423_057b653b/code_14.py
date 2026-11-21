import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// Tile dimensions: 8x16 spatial points per block = 256 threads
// BLOCK_W=32 ensures warp-coalesced reads when W >= 32
#define BLOCK_H 8
#define BLOCK_W 32

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int block_idx = blockIdx.x;
    int total_hw = H * W;
    
    // Map block index to batch and spatial tile start
    int n = block_idx / total_hw;
    int hw_idx_in_batch = block_idx % total_hw;
    
    int h_start = (hw_idx_in_batch / BLOCK_W) * BLOCK_W;
    int w_start = (hw_idx_in_batch % BLOCK_W) * BLOCK_W;

    int tid = threadIdx.x;
    int th = tid / BLOCK_W; // Row within tile
    int tw = tid % BLOCK_W; // Col within tile (0..31)

    int h = h_start + th;
    int w = w_start + tw;

    // Boundary check
    if (h >= H || w >= W) return;

    // Dynamic shared memory for the tile: [C][BLOCK_H][BLOCK_W] flattened
    extern __shared__ float tile[];
    int smem_stride = BLOCK_W;

    // Coalesced global memory load
    // For fixed c and warp (constant th), tw varies 0..31 -> contiguous memory access
    int base_global = n * C * H * W + h * W + w;
    for (int c = 0; c < C; ++c) {
        tile[(c * BLOCK_H + th) * smem_stride + tw] = x[base_global + c * H * W];
    }
    __syncthreads();

    // Reduce across channels in shared memory
    float min_val = tile[(0 * BLOCK_H + th) * smem_stride + tw];
    #pragma unroll
    for (int c = 1; c < C; ++c) {
        float val = tile[(c * BLOCK_H + th) * smem_stride + tw];
        if (val < min_val) min_val = val;
    }

    // Write output and apply tanh twice
    out[n * total_hw + h * W + w] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = BLOCK_H * BLOCK_W; // 256
    int blocks = (N * H * W + threads - 1) / threads;
    size_t smem_size = C * BLOCK_H * BLOCK_W * sizeof(float);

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


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
