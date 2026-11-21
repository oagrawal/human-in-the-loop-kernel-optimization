import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W, size_t smem_size) {
    extern __shared__ float s_mem[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H * W;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    // Coalesced load into shared memory: each thread loads one element per channel
    if (idx < total) {
        int n = idx / (H * W);
        int hw = idx % (H * W);
        int h = hw / W;
        int w = hw % W;

        for (int c = 0; c < C; ++c) {
            int global_idx = n * C * H * W + c * H * W + h * W + w;
            s_mem[c * block_size + tid] = x[global_idx];
        }
    }
    // Ensure all threads synchronize before reading from shared memory
    __syncthreads();

    if (idx < total) {
        float min_val = __FLT_MAX__;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float val = s_mem[c * block_size + tid];
            if (val < min_val) min_val = val;
        }
        out[idx] = tanhf(tanhf(min_val));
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
    // Allocate dynamic shared memory: C channels * 256 threads * 4 bytes
    size_t smem_size = C * threads * sizeof(float);

    fused_min_tanh_kernel<<<blocks, threads, smem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W, smem_size);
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
    Tanh, and another Tanh using custom CUDA code with shared memory optimization.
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
