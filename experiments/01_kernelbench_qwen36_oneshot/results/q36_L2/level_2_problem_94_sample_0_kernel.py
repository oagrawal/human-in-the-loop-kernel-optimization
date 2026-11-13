import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused GEMM, BiasAdd, Hardtanh, and Mish
fused_kernel_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 8

__global__ void fused_gemm_bias_hardtanh_mish_kernel(
    const float* A, const float* B, const float* bias, float* C,
    int batch_size, int in_features, int out_features) {
    
    int tile_m_start = blockIdx.y * BLOCK_M;
    int tile_n_start = blockIdx.x * BLOCK_N;
    
    __shared__ float sA[BLOCK_M][BLOCK_K];
    __shared__ float sB[BLOCK_N][BLOCK_K];
    
    int i = threadIdx.x;
    int j = threadIdx.y;
    
    float sum = 0.0f;
    
    for (int k = 0; k < in_features; k += BLOCK_K) {
        // Load A tile
        if (tile_m_start + i < batch_size) {
            for (int p = 0; p < BLOCK_K; p++) {
                if (k + p < in_features) {
                    sA[i][p] = A[(tile_m_start + i) * in_features + (k + p)];
                } else {
                    sA[i][p] = 0.0f;
                }
            }
        } else {
            for (int p = 0; p < BLOCK_K; p++) {
                sA[i][p] = 0.0f;
            }
        }
        
        // Load B tile
        if (tile_n_start + j < out_features) {
            for (int p = 0; p < BLOCK_K; p++) {
                if (k + p < in_features) {
                    sB[j][p] = B[(tile_n_start + j) * in_features + (k + p)];
                } else {
                    sB[j][p] = 0.0f;
                }
            }
        } else {
            for (int p = 0; p < BLOCK_K; p++) {
                sB[j][p] = 0.0f;
            }
        }
        
        __syncthreads();
        
        for (int p = 0; p < BLOCK_K; p++) {
            sum += sA[i][p] * sB[j][p];
        }
        
        __syncthreads();
    }
    
    float val = sum;
    // Add bias
    if (tile_n_start + j < out_features) {
        val += bias[tile_n_start + j];
    }
    
    // Hardtanh
    if (val < -1.0f) val = -1.0f;
    else if (val > 1.0f) val = 1.0f;
    
    // Mish: x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    float exp_val = expf(val);
    float softplus_val = logf(1.0f + exp_val);
    float tanh_softplus = tanhf(softplus_val);
    float mish_val = val * tanh_softplus;
    
    if (tile_m_start + i < batch_size && tile_n_start + j < out_features) {
        C[(tile_m_start + i) * out_features + (tile_n_start + j)] = mish_val;
    }
}

torch::Tensor fused_gemm_bias_hardtanh_mish_cuda(
    torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    
    auto batch_size = A.size(0);
    auto in_features = A.size(1);
    auto out_features = B.size(0);
    
    auto C = torch::zeros({batch_size, out_features}, A.options());
    
    dim3 block(BLOCK_M, BLOCK_N);
    dim3 grid((out_features + BLOCK_N - 1) / BLOCK_N, 
              (batch_size + BLOCK_M - 1) / BLOCK_M);
    
    fused_gemm_bias_hardtanh_mish_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), bias.data_ptr<float>(), 
        C.data_ptr<float>(), batch_size, in_features, out_features);
    
    return C;
}
"""

fused_kernel_cpp_source = (
    "torch::Tensor fused_gemm_bias_hardtanh_mish_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);"
)

# Compile the inline CUDA code
fused_kernel = load_inline(
    name="fused_kernel",
    cpp_sources=fused_kernel_cpp_source,
    cuda_sources=fused_kernel_source,
    functions=["fused_gemm_bias_hardtanh_mish_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcudart"],
)


class ModelNew(nn.Module):
    """
    Optimized model with fused GEMM, BiasAdd, Hardtanh, and Mish operations.
    """
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=True)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)
        self.fused_kernel = fused_kernel

    def forward(self, x):
        # Combine Linear's bias with the separate bias parameter
        total_bias = self.gemm.bias + self.bias
        # Perform fused GEMM + BiasAdd + Hardtanh + Mish
        x = self.fused_kernel.fused_gemm_bias_hardtanh_mish_cuda(
            x, self.gemm.weight, total_bias
        )
        # Apply GroupNorm
        x = self.groupnorm(x)
        return x