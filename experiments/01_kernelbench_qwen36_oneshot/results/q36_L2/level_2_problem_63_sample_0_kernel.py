import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused GEMM + ReLU + Division
fused_gemm_relu_div_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 8
#define WARP_SIZE 32

__global__ void fused_gemm_relu_div_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features,
    float divisor
) {
    // Shared memory for tiles
    __shared__ float tile_x[BLOCK_M][BLOCK_K];
    __shared__ float tile_w[BLOCK_N][BLOCK_K];

    // Thread indices
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int bx = blockIdx.x % gridDim.x;
    int by = blockIdx.y;
    
    // Output tile coordinates
    int out_row = by * BLOCK_M + tid / (BLOCK_N / WARP_SIZE);
    int out_col = bx * BLOCK_N + tid % (BLOCK_N / WARP_SIZE);

    // Check if the thread is within the output tile bounds
    if (out_row >= batch_size || out_col >= out_features) return;

    // Accumulator for dot product
    float sum = 0.0f;

    // Loop over K dimension in tiles
    for (int k = 0; k < in_features; k += BLOCK_K) {
        // Load tile from x
        int x_row = out_row;
        int x_col = k + tid / (BLOCK_N / WARP_SIZE);
        if (x_col < in_features) {
            tile_x[tid / (BLOCK_N / WARP_SIZE)][tid % (BLOCK_K / (BLOCK_N / WARP_SIZE))] = 
                x[x_row * in_features + x_col];
        } else {
            tile_x[tid / (BLOCK_N / WARP_SIZE)][tid % (BLOCK_K / (BLOCK_N / WARP_SIZE))] = 0.0f;
        }

        // Load tile from w
        int w_row = out_col;
        int w_col = k + tid / (BLOCK_M / WARP_SIZE);
        if (w_col < in_features) {
            tile_w[tid / (BLOCK_M / WARP_SIZE)][tid % (BLOCK_K / (BLOCK_M / WARP_SIZE))] = 
                w[w_row * in_features + w_col];
        } else {
            tile_w[tid / (BLOCK_M / WARP_SIZE)][tid % (BLOCK_K / (BLOCK_M / WARP_SIZE))] = 0.0f;
        }

        __syncthreads();

        // Compute partial dot product
        for (int p = 0; p < BLOCK_K; p++) {
            sum += tile_x[tid / (BLOCK_N / WARP_SIZE)][p] * tile_w[tid / (BLOCK_M / WARP_SIZE)][p];
        }

        __syncthreads();
    }

    // Add bias
    sum += b[out_col];

    // Apply ReLU
    if (sum < 0.0f) sum = 0.0f;

    // Divide by divisor
    sum /= divisor;

    // Store result
    out[out_row * out_features + out_col] = sum;
}
"""

fused_gemm_relu_div_cpp_source = """
torch::Tensor fused_gemm_relu_div_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b,
    float divisor
);
"""

# Compile the inline CUDA code
fused_gemm_relu_div = load_inline(
    name="fused_gemm_relu_div",
    cpp_sources=fused_gemm_relu_div_cpp_source,
    cuda_sources=fused_gemm_relu_div_source,
    functions=["fused_gemm_relu_div_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.divisor = divisor
        self.fused_op = fused_gemm_relu_div

    def forward(self, x):
        # Get weights and bias from the linear layer
        weight = self.linear.weight  # [out_features, in_features]
        bias = self.linear.bias      # [out_features]
        
        # Perform fused GEMM + ReLU + Division
        out = self.fused_op.fused_gemm_relu_div_cuda(x, weight, bias, self.divisor)
        return out

def get_inputs():
    batch_size = 1024
    in_features = 8192
    return [torch.rand(batch_size, in_features, device='cuda')]

def get_init_inputs():
    batch_size = 1024
    in_features = 8192
    out_features = 8192
    divisor = 2.0
    return [in_features, out_features, divisor]