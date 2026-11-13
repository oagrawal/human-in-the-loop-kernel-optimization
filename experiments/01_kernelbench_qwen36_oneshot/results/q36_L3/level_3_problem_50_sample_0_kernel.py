import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused attention scores computation with masking and ReLU
attention_scores_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__global__ void attention_scores_kernel(
    const float* __restrict__ q, 
    const float* __restrict__ k, 
    float* __restrict__ out, 
    int B, 
    int nh, 
    int T, 
    int d, 
    float scale
) {
    int bh = blockIdx.z;
    int row_tile = blockIdx.y;
    int col_tile = blockIdx.x;
    int row_idx = threadIdx.y;
    int col_idx = threadIdx.x;

    int row = row_tile * BLOCK_SIZE + row_idx;
    int col = col_tile * BLOCK_SIZE + col_idx;

    if (row >= T || col >= T) {
        return;
    }

    extern __shared__ float sh_mem[];
    float* sh_q = sh_mem;
    float* sh_k = sh_mem + BLOCK_SIZE * d;

    float sum = 0.0f;

    // Tile over d dimension
    for (int p = 0; p < d; p += BLOCK_SIZE) {
        // Load Q tile: q[bh, row, p + col_idx]
        int q_idx = bh * T * d + row * d + p + col_idx;
        sh_q[row_idx * d + col_idx] = q[q_idx];

        // Load K tile: k[bh, col, p + row_idx]
        int k_idx = bh * T * d + col * d + p + row_idx;
        sh_k[col_idx * d + row_idx] = k[k_idx];

        __syncthreads();

        // Compute partial dot product
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            sum += sh_q[row_idx * d + i] * sh_k[col_idx * d + i];
        }

        __syncthreads();
    }

    float val = sum * scale;

    // Apply causal mask and ReLU
    if (col > row) {
        val = 0.0f;
    } else {
        val = fmaxf(0.0f, val);
    }

    out[bh * T * T + row * T + col] = val;
}

torch::Tensor attention_scores_cuda(torch::Tensor q, torch::Tensor k) {
    // q: (B, nh, T, d)
    // k: (B, nh, T, d)
    // out: (B, nh, T, T)
    
    auto B = q.size(0);
    auto nh = q.size(1);
    auto T = q.size(2);
    auto d = q.size(3);
    
    auto out = torch::zeros({B, nh, T, T}, q.options());
    
    const int block_size = BLOCK_SIZE;
    const int num_blocks_x = (T + block_size - 1) / block_size;
    const int num_blocks_y = num_blocks_x;
    const int num_blocks_z = B * nh;
    
    const int shared_mem_size = 2 * block_size * d * sizeof(float);
    
    const float scale = 1.0f / sqrtf((float)d);
    
    attention_scores_kernel<<<dim3(num_blocks_x, num_blocks_y, num_blocks_z), 
                              dim3(block_size, block_size), 
                              shared_mem_size>>>(
        q.data_ptr<float>(), 
        k.data_ptr<float>(), 
        out.data_ptr<float>(), 
        B, nh, T, d, scale
    );
    
    return out;
}
"""

attention_scores_cpp_source = (
    "torch::Tensor attention_scores_cuda(torch::Tensor q, torch::Tensor k);"
)

# Compile the inline CUDA code
attention_scores = load_inline(
    name="attention_scores",
    cpp_sources=attention_scores_cpp_source,
    cuda_sources=attention_scores_source,
    functions=["attention_scores_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    """
    Optimized multi-head masked self-attention layer using custom CUDA operator.
    """
    def __init__(self, n_embd, n_head, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head
        self.n_embd = n_embd
        # Note: bias buffer is no longer needed as masking is handled in CUDA kernel
        self.attention_scores_func = attention_scores.attention_scores_cuda

    def forward(self, x):
        B, T, C = x.size()

        # Linear projection and split
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape for attention
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # Custom fused attention scores kernel
        # Computes Q @ K.T, applies causal mask, and ReLU
        att = self.attention_scores_func(q, k)

        # Attention output
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.c_proj(y)

        return y

batch_size = 16
max_seqlen = 1024
n_embd = 768
n_head = 12

def get_inputs():
    return [torch.rand(batch_size, max_seqlen, n_embd)]

def get_init_inputs():
    return [n_embd, n_head, max_seqlen]