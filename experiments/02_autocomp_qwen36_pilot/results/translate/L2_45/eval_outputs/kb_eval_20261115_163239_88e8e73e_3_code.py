import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_mlp_lse_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W1,
    const float* __restrict__ b1,
    const float* __restrict__ W2,
    const float* __restrict__ b2,
    float* __restrict__ out,
    int B, int I, int H, int O)
{
    int b = blockIdx.x;
    if (b >= B) return;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Shared memory for intermediate activations
    extern __shared__ float shmem[];
    float* sh_h = shmem;
    float* sh_o = shmem + H;

    // 1. Load input for batch b into shared memory
    for (int i = tid; i < I; i += nthreads) {
        sh_h[i] = x[b * I + i];
    }
    __syncthreads();

    // 2. Compute Linear1 + Sigmoid into shared memory
    for (int h = tid; h < H; h += nthreads) {
        float val = b1[h];
        const float* w1_row = W1 + h * I;
        for (int i = 0; i < I; i++) {
            val += sh_h[i] * w1_row[i];
        }
        sh_h[h] = 1.0f / (1.0f + expf(-val));
    }
    __syncthreads();

    // 3. Compute Linear2 into shared memory
    for (int o = tid; o < O; o += nthreads) {
        float val = b2[o];
        const float* w2_row = W2 + o * H;
        for (int h = 0; h < H; h++) {
            val += sh_h[h] * w2_row[h];
        }
        sh_o[o] = val;
    }
    __syncthreads();

    // 4. Stable LogSumExp reduction using warp-level primitives
    float local_max = -1e30f;
    float local_sum = 0.0f;
    
    // Find max and accumulate exp(x - max) per thread
    for (int i = tid; i < O; i += nthreads) {
        float val = sh_o[i];
        if (val > local_max) local_max = val;
    }
    
    // Warp-level reduction for max
    for (int mask = warpSize / 2; mask > 0; mask /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, mask));
    }
    local_max = __shfl_sync(0xffffffff, local_max, 0);
    
    for (int i = tid; i < O; i += nthreads) {
        local_sum += expf(sh_o[i] - local_max);
    }
    
    // Warp-level reduction for sum
    for (int mask = warpSize / 2; mask > 0; mask /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, mask);
    }
    local_sum = __shfl_sync(0xffffffff, local_sum, 0);
    
    // Write final result
    if (tid == 0) {
        out[b] = logf(local_sum) + local_max;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_mlp_lse_forward(
    torch::Tensor x,
    torch::Tensor W1,
    torch::Tensor b1,
    torch::Tensor W2,
    torch::Tensor b2) {
    
    int B = x.size(0);
    int I = x.size(1);
    int H = W1.size(0);
    int O = W2.size(0);
    
    auto out = torch::empty({B}, x.options());
    
    // Configuration: 256 threads per block, 1 block per batch
    int threads = 256;
    int blocks = B;
    size_t shmem_size = (H + O) * sizeof(float);
    
    fused_mlp_lse_kernel<<<blocks, threads, shmem_size>>>(
        x.data_ptr<float>(),
        W1.data_ptr<float>(),
        b1.data_ptr<float>(),
        W2.data_ptr<float>(),
        b2.data_ptr<float>(),
        out.data_ptr<float>(),
        B, I, H, O
    );
    
    return out;
}

PYBIND11_MODULE(fused_mlp_ext, m) {
    m.def("forward", &fused_mlp_lse_forward, "Fused MLP + LogSumExp forward pass");
}
"""

# Load the fused extension
extension = load_inline(
    name='fused_mlp_ext',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80'],
    extra_cflags=['-std=c++17'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses Linear1, Sigmoid, Linear2, and LogSumExp
    into a single high-performance CUDA kernel.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size, bias=True)
        self.linear2 = nn.Linear(hidden_size, output_size, bias=True)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        # Ensure contiguous memory layout for efficient GPU access
        x = x.contiguous()
        
        # Execute fused kernel
        return extension.forward(
            x, 
            self.linear1.weight, 
            self.linear1.bias, 
            self.linear2.weight, 
            self.linear2.bias
        )
