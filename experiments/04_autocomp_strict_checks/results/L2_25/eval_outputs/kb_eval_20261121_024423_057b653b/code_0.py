import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Coalesced channel access + shared memory reduction
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    // Map 1D block index to (n, h, w) spatial coordinates
    int hw = blockIdx.x;
    int total_hw = H * W;
    
    if (hw >= N * total_hw) return;
    
    int n = hw / total_hw;
    // h and w are implicitly handled via hw % total_hw
    
    int c = threadIdx.x;
    
    // Coalesced load: consecutive threads (c) access consecutive channels for the same (n, h, w)
    // Memory layout is (N, C, H, W), so channel stride is H*W
    int idx_x = n * C * total_hw + c * total_hw + (hw % total_hw);
    float val = x[idx_x];
    
    // Shared memory for parallel reduction
    extern __shared__ float sdata[];
    sdata[c] = val;
    __syncthreads();
    
    // Tree reduction for minimum across channels
    for (int s = C >> 1; s > 0; s >>= 1) {
        if (c < s) {
            sdata[c] = min(sdata[c], sdata[c + s]);
        }
        __syncthreads();
    }
    
    // Write result to output tensor
    if (c == 0) {
        float min_val = sdata[0];
        // Output shape is (N, 1, H, W), so stride for channel dim is 0
        int idx_out = n * total_hw + (hw % total_hw);
        out[idx_out] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());

    // Execution config optimized for coalescing:
    // Grid: 1D over N*H*W, Block: 1D over C channels
    dim3 blocks(N * H * W);
    dim3 threads(C);
    int shared_mem = C * sizeof(float);

    fused_min_tanh_kernel<<<blocks, threads, shared_mem>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    return out;
}
"""

# C++ wrapper source
cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

# Compile and load the custom extension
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
    Tanh, and another Tanh using custom CUDA code with coalesced memory accesses.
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
