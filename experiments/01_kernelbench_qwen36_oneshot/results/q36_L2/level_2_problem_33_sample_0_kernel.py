import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA Kernel Source
gemm_scale_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 32
#define BLOCK_THREADS 1024

__shared__ float sA[BLOCK_M][BLOCK_K];
__shared__ float sB[BLOCK_K][BLOCK_N];

__global__ void gemm_scale_kernel(const float* __restrict__ x, 
                                  const float* __restrict__ w, 
                                  const float* __restrict__ b, 
                                  const float* __restrict__ scale, 
                                  float* __restrict__ out, 
                                  int batch_size, 
                                  int in_features, 
                                  int out_features) {
    int tid = threadIdx.x;
    
    // Global coordinates
    int global_col = blockIdx.x * BLOCK_N + (tid % BLOCK_N);
    int global_row = blockIdx.y * BLOCK_M + (tid / BLOCK_N);

    // Check bounds
    if (global_row >= batch_size || global_col >= out_features) {
        return;
    }

    float sum = 0.0f;

    // Loop over K dimension in tiles
    for (int k = 0; k < in_features; k += BLOCK_K) {
        // Load sA
        // sA is [BLOCK_M][BLOCK_K]
        // Thread tid handles sA[r][k_idx] where r = tid / BLOCK_N, k_idx = tid % BLOCK_K
        // But we need to load the whole tile sA.
        // sA[r][k_idx] = x[global_row][k + k_idx]
        // r = tid / BLOCK_N -> 0..31
        // k_idx = tid % BLOCK_K -> 0..31
        int r = tid / BLOCK_N;
        int k_idx = tid % BLOCK_K;
        
        // Coalesced access for x: global_row is constant for warp, k_idx varies.
        sA[r][k_idx] = x[global_row * in_features + k + k_idx];
        
        // Load sB
        // sB is [BLOCK_K][BLOCK_N]
        // Thread tid handles sB[k_idx][c] where k_idx = tid / BLOCK_N, c = tid % BLOCK_N
        // But we need to load the whole tile sB.
        // sB[k_idx][c] = w[(k + k_idx) * out_features + global_col]
        // k_idx = tid / BLOCK_N -> 0..31
        // c = tid % BLOCK_N -> 0..31
        int k_idx_b = tid / BLOCK_N;
        int c = tid % BLOCK_N;
        
        // Coalesced access for w: c is constant for warp, k_idx varies.
        // w is transposed, so w[k][c] is coalesced.
        sB[k_idx_b][c] = w[(k + k_idx_b) * out_features + global_col];
        
        __syncthreads();

        // Compute dot product
        for (int kk = 0; kk < BLOCK_K; kk++) {
            sum += sA[r][kk] * sB[kk][c];
        }
        
        __syncthreads();
    }

    // Apply bias and scale
    sum = sum * scale[global_col] + b[global_col];
    
    // Store result
    out[global_row * out_features + global_col] = sum;
}
"""

gemm_scale_cpp_source = """
void gemm_scale_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor scale, torch::Tensor out) {
    int batch_size = x.size(0);
    int in_features = x.size(1);
    int out_features = w.size(0); // w is transposed, so size(0) is in_features? No.
    // w is passed as transposed, so w.size(0) is in_features, w.size(1) is out_features.
    // But in kernel, we use out_features.
    // Let's pass out_features explicitly or infer.
    // Actually, w is (in, out). So w.size(1) is out_features.
    out_features = w.size(1);
    
    const int block_size = BLOCK_THREADS;
    const int grid_x = (out_features + BLOCK_N - 1) / BLOCK_N;
    const int grid_y = (batch_size + BLOCK_M - 1) / BLOCK_M;
    const int grid_z = (in_features + BLOCK_K - 1) / BLOCK_K;
    
    dim3 grid(grid_x, grid_y, grid_z);
    dim3 block(block_size);
    
    gemm_scale_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        scale.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );
}
"""

# Compile the inline CUDA code
gemm_scale = load_inline(
    name="gemm_scale",
    cpp_sources=gemm_scale_cpp_source,
    cuda_sources=gemm_scale_source,
    functions=["gemm_scale_cuda"],
    verbose=True,
    extra_cflags=[],
    extra_ldflags=[],
)


class ModelNew(nn.Module):
    """
    Optimized model with custom GEMM + Scale kernel and BatchNorm.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # We need weights and bias for the GEMM.
        # We can initialize them similar to nn.Linear.
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        batch_size, in_features = x.shape
        out_features = self.weight.shape[0]
        
        # Transpose weight for coalesced access in kernel
        # w is (out, in), we need (in, out) for kernel
        w_t = self.weight.t().contiguous()
        
        # Allocate output tensor
        out = torch.zeros(batch_size, out_features, device=x.device, dtype=x.dtype)
        
        # Call custom kernel
        gemm_scale.gemm_scale_cuda(x, w_t, self.bias, self.scale, out)
        
        # Apply BatchNorm
        out = self.bn(out)
        
        return out