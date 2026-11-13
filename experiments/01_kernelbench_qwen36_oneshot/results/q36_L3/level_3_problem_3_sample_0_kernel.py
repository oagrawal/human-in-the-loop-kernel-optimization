import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernels for Linear and Linear+ReLU
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE_M 16
#define TILE_N 16
#define TILE_K 16

__global__ void linear_relu_kernel(const float* x, const float* w, const float* b, float* out, int M, int K, int N) {
    __shared__ float s_x[TILE_M][TILE_K];
    __shared__ float s_w[TILE_K][TILE_N];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    
    int row = by * TILE_M + ty;
    int col = bx * TILE_N + tx;
    
    float sum = 0.0f;
    
    for (int k = 0; k < K; k += TILE_K) {
        if (row < M && (k + tx) < K) {
            s_x[ty][tx] = x[row * K + k + tx];
        } else {
            s_x[ty][tx] = 0.0f;
        }
        
        if (col < N && (k + ty) < K) {
            s_w[ty][tx] = w[col * K + k + ty];
        } else {
            s_w[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        for (int p = 0; p < TILE_K; ++p) {
            sum += s_x[ty][p] * s_w[p][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        float val = sum + b[col];
        out[row * N + col] = fmaxf(0.0f, val);
    }
}

__global__ void linear_kernel(const float* x, const float* w, const float* b, float* out, int M, int K, int N) {
    __shared__ float s_x[TILE_M][TILE_K];
    __shared__ float s_w[TILE_K][TILE_N];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    
    int row = by * TILE_M + ty;
    int col = bx * TILE_N + tx;
    
    float sum = 0.0f;
    
    for (int k = 0; k < K; k += TILE_K) {
        if (row < M && (k + tx) < K) {
            s_x[ty][tx] = x[row * K + k + tx];
        } else {
            s_x[ty][tx] = 0.0f;
        }
        
        if (col < N && (k + ty) < K) {
            s_w[ty][tx] = w[col * K + k + ty];
        } else {
            s_w[ty][tx] = 0.0f;
        }
        
        __syncthreads();
        
        for (int p = 0; p < TILE_K; ++p) {
            sum += s_x[ty][p] * s_w[p][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        float val = sum + b[col];
        out[row * N + col] = val;
    }
}

torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto M = x.size(0);
    auto K = x.size(1);
    auto N = w.size(0);
    
    auto out = torch::zeros({M, N}, x.options());
    
    dim3 block(TILE_N, TILE_M);
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    
    linear_relu_kernel<<<grid, block>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), M, K, N);
    
    return out;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto M = x.size(0);
    auto K = x.size(1);
    auto N = w.size(0);
    
    auto out = torch::zeros({M, N}, x.options());
    
    dim3 block(TILE_N, TILE_M);
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    
    linear_kernel<<<grid, block>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), M, K, N);
    
    return out;
}
"""

cpp_source = (
    "torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
    "torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
)

# Compile the inline CUDA code
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["linear_relu_cuda", "linear_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param hidden_layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(ModelNew, self).__init__()
        
        self.layers = nn.ModuleList()
        current_size = input_size
        
        for size in hidden_layer_sizes:
            self.layers.append(nn.Linear(current_size, size))
            current_size = size
        
        self.layers.append(nn.Linear(current_size, output_size))
    
    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        for i, layer in enumerate(self.layers):
            w = layer.weight
            b = layer.bias
            
            # Use custom CUDA operators for fused Linear+ReLU and Linear
            if i < len(self.layers) - 1:
                # Hidden layers: Linear + ReLU
                x = custom_ops.linear_relu_cuda(x.contiguous(), w.contiguous(), b.contiguous())
            else:
                # Output layer: Linear only
                x = custom_ops.linear_cuda(x.contiguous(), w.contiguous(), b.contiguous())
        
        return x