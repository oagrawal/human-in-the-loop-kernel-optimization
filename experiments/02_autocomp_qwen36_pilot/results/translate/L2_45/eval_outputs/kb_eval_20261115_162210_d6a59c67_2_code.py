import torch
import torch.nn as nn
from torch.utils import cpp_extension

# CUDA source code for the fused forward pass
cuda_sources = r"""
__global__ void fused_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    float* __restrict__ out,
    int batch_size, int input_size, int hidden_size, int output_size) {

    int b = blockIdx.x;
    if (b >= batch_size) return;

    // Shared memory layout:
    // h: hidden_size floats
    // o: output_size floats
    // sum_exp: blockDim.x floats (for sum reduction)
    // max_arr: blockDim.x floats (for max reduction)
    extern __shared__ float smem[];
    float* h = smem;
    float* o = smem + hidden_size;
    float* sum_exp = smem + hidden_size + output_size;
    float* max_arr = smem + hidden_size + output_size + blockDim.x;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    // 1. Compute h = sigmoid(x[b] @ w1.T + b1)
    // w1 layout: (hidden_size, input_size)
    for (int j = tid; j < hidden_size; j += nthreads) {
        float sum = 0.0f;
        const float* x_row = x + b * input_size;
        const float* w1_row = w1 + j * input_size;
        for (int i = 0; i < input_size; ++i) {
            sum += x_row[i] * w1_row[i];
        }
        sum += b1[j];
        // Sigmoid: 1 / (1 + exp(-x))
        float exp_neg = expf(-sum);
        h[j] = 1.0f / (1.0f + exp_neg);
    }
    __syncthreads();

    // 2. Compute o = h @ w2.T + b2
    // w2 layout: (output_size, hidden_size)
    for (int k = tid; k < output_size; k += nthreads) {
        float sum = 0.0f;
        const float* w2_row = w2 + k * hidden_size;
        for (int j = 0; j < hidden_size; ++j) {
            sum += h[j] * w2_row[j];
        }
        o[k] = sum + b2[k];
    }
    __syncthreads();

    // 3. LogSumExp Reduction
    // Find max value in o[]
    float max_val = -1e30f;
    for (int k = tid; k < output_size; k += nthreads) {
        if (o[k] > max_val) max_val = o[k];
    }
    max_arr[tid] = max_val;
    __syncthreads();

    // Block-wide max reduction
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (max_arr[tid + stride] > max_arr[tid]) {
                max_arr[tid] = max_arr[tid + stride];
            }
        }
        __syncthreads();
    }
    max_val = max_arr[0];

    // Compute sum(exp(o - max))
    float my_sum = 0.0f;
    for (int k = tid; k < output_size; k += nthreads) {
        my_sum += expf(o[k] - max_val);
    }
    sum_exp[tid] = my_sum;
    __syncthreads();

    // Block-wide sum reduction
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sum_exp[tid] += sum_exp[tid + stride];
        }
        __syncthreads();
    }

    // Write final result
    if (tid == 0) {
        out[b] = logf(sum_exp[0]) + max_val;
    }
}
"""

# C++ source code for PyTorch extension binding
cpp_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

void fused_forward_cuda(
    torch::Tensor x, torch::Tensor w1, torch::Tensor b1,
    torch::Tensor w2, torch::Tensor b2, torch::Tensor out) {
    
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = w1.size(0);
    int output_size = w2.size(0);
    int block_size = 256; // Power of 2 required for reduction loops

    // Calculate shared memory size dynamically
    size_t shared_mem_size = (hidden_size + output_size + block_size + block_size) * sizeof(float);

    fused_forward_kernel<<<batch_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), b2.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, input_size, hidden_size, output_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_forward", &fused_forward_cuda, "Fused forward pass (Linear -> Sigmoid -> Linear -> LogSumExp)");
}
"""

# Load the inline extension
ext = cpp_extension.load_inline(
    name="model_ext",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3", "--expt-extended-lambda"],
    is_python_module=False
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew using a single fused CUDA kernel.
    Replaces sequential PyTorch operations with a custom kernel to 
    eliminate intermediate memory traffic and kernel launch overhead.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Allocate output tensor on the same device as input
        out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        
        # Call fused CUDA kernel
        ext.fused_forward(
            x,
            self.linear1.weight,
            self.linear1.bias,
            self.linear2.weight,
            self.linear2.bias,
            out
        )
        return out
