import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused GEMM + Sigmoid + Scaling + Residual Add
fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 128

__global__ void fused_kernel(const float* x, const float* weight, const float* bias, float* out, 
                             int batch_size, int input_size, int hidden_size, float scaling_factor) {
    int batch = blockIdx.z;
    if (batch >= batch_size) return;
    
    int row = blockIdx.y * BLOCK_M + threadIdx.y;
    int col = blockIdx.x * BLOCK_N + threadIdx.x;
    
    if (row >= hidden_size || col >= hidden_size) return;
    
    extern __shared__ char shared_mem[];
    float* s_x = (float*)shared_mem;
    float* s_w = s_x + BLOCK_N;
    
    float reg_val = 0.0f;
    
    for (int k = 0; k < input_size; k += BLOCK_N) {
        __syncthreads();
        if (threadIdx.x < BLOCK_N) {
            s_x[threadIdx.x] = x[batch * input_size + col + threadIdx.x];
        }
        if (threadIdx.y < BLOCK_M) {
            s_w[threadIdx.y * BLOCK_N + threadIdx.x] = weight[row * input_size + col + threadIdx.x];
        }
        __syncthreads();
        
        for (int t = 0; t < BLOCK_N; ++t) {
            reg_val += s_x[t] * s_w[threadIdx.y * BLOCK_N + t];
        }
    }
    
    reg_val += bias[row];
    
    // Numerically stable sigmoid approximation
    float sig = 1.0f / (1.0f + expf(-reg_val));
    
    float residual = x[batch * input_size + row];
    float out_val = sig * scaling_factor + residual;
    
    out[batch * hidden_size + row] = out_val;
}

torch::Tensor fused_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    auto batch_size = x.size(0);
    auto input_size = x.size(1);
    auto hidden_size = weight.size(0);
    
    auto out = torch::empty_like(x);
    
    dim3 block(BLOCK_N, BLOCK_M, 1);
    dim3 grid((hidden_size + BLOCK_N - 1) / BLOCK_N, 
              (hidden_size + BLOCK_M - 1) / BLOCK_M, 
              batch_size);
              
    size_t shared_mem_size = (BLOCK_N + BLOCK_M * BLOCK_N) * sizeof(float);
    
    fused_kernel<<<grid, block, shared_mem_size>>>(
        x.data_ptr<float>(), 
        weight.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        out.data_ptr<float>(), 
        batch_size, 
        input_size, 
        hidden_size, 
        scaling_factor
    );
    
    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor);"
)

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scaling_factor = scaling_factor
        
        # Initialize weights and bias similar to nn.Linear
        self.weight = nn.Parameter(torch.empty(hidden_size, input_size))
        self.bias = nn.Parameter(torch.empty(hidden_size))
        self.reset_parameters()

    def reset_parameters(self):
        # Match nn.Linear initialization: kaiming_uniform for weight, uniform for bias
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return fused_ops.fused_cuda(x, self.weight, self.bias, self.scaling_factor)


def get_inputs():
    return [torch.rand(batch_size, input_size)]


def get_init_inputs():
    return [input_size, hidden_size, scaling_factor]