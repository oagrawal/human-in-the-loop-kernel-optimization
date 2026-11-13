import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused attention
fused_attention_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Fused Attention Kernel
// Computes: O = softmax(Q @ K^T / sqrt(D)) @ V
// Optimized for FP32, fuses matmul, softmax, and second matmul
// Assumes Q, K, V shape: [B, H, S, D]
// Uses shared memory to reduce global memory traffic
__global__ void fused_attention_kernel(const float* Q, const float* K, const float* V, float* O, int B, int H, int S, int D, float scale) {
    // Grid-stride loop is not used here; we launch one block per (b, h, i)
    // blockIdx.x = b * H * S + h * S + i
    // threadIdx.x = j (index for K and V)
    
    int i = blockIdx.x % S; // Output sequence index
    int h = (blockIdx.x / S) % H;
    int b = blockIdx.x / (S * H);
    int j = threadIdx.x;    // Corresponds to K index j
    
    // Shared memory layout:
    // smem_Q: D floats (Q[b, h, i, :])
    // smem_logits: S floats (logits for each j)
    // smem_exp: S floats (exp(logits - max))
    // smem_O: D floats (accumulated output)
    // Total size: D + 2*S + D = 2*D + 2*S floats
    
    extern __shared__ float smem[];
    float* _smem_Q = smem;
    float* _smem_logits = (float*)((char*)smem + D * sizeof(float));
    float* _smem_exp = (float*)((char*)_smem_logits + S * sizeof(float));
    float* _smem_O = (float*)((char*)_smem_exp + S * sizeof(float));
    
    // Load Q[b, h, i, :] into shared memory
    // Q is [B, H, S, D], so Q[b, h, i, :] is contiguous
    const float* Q_ptr = Q + b * H * S * D + h * S * D + i * D;
    
    // Each thread j loads 2 elements (since D=1024, S=512, D=2*S)
    // Use float2 for coalesced load
    float2 q_val = make_float2(Q_ptr[j*2], Q_ptr[j*2+1]);
    _smem_Q[j*2] = q_val.x;
    _smem_Q[j*2+1] = q_val.y;
    
    __syncthreads();
    
    // Load K[b, h, j, :] and V[b, h, j, :]
    const float* K_ptr = K + b * H * S * D + h * S * D + j * D;
    const float* V_ptr = V + b * H * S * D + h * S * D + j * D;
    
    // Compute dot product Q[b, h, i, :] . K[b, h, j, :]
    float dot = 0.0f;
    // Use float4 for vectorized dot product
    #pragma unroll
    for (int k = 0; k < D/4; k++) {
        float4 k_val = *((const float4*)(K_ptr + k*4));
        float4 q_val4 = *((const float4*)(_smem_Q + k*4));
        dot += k_val.x * q_val4.x;
        dot += k_val.y * q_val4.y;
        dot += k_val.z * q_val4.z;
        dot += k_val.w * q_val4.w;
    }
    
    // Scale the logits
    dot *= scale;
    
    // Store logits in shared memory for reduction
    _smem_logits[j] = dot;
    __syncthreads();
    
    // Reduce max over all j
    for (int stride = S/2; stride > 0; stride >>= 1) {
        if (j < stride) {
            float other = _smem_logits[j + stride];
            if (other > _smem_logits[j]) {
                _smem_logits[j] = other;
            }
        }
        __syncthreads();
    }
    float max_val = _smem_logits[0];
    
    // Compute exp(logits - max) and store in smem_exp
    float exp_val = expf(_smem_logits[j] - max_val);
    _smem_exp[j] = exp_val;
    __syncthreads();
    
    // Reduce sum over all j
    for (int stride = S/2; stride > 0; stride >>= 1) {
        if (j < stride) {
            _smem_exp[j] += _smem_exp[j + stride];
        }
        __syncthreads();
    }
    float sum_val = _smem_exp[0];
    
    // Compute softmax value
    float softmax_val = exp_val / sum_val;
    
    // Initialize smem_O to 0 (only thread 0 does this)
    if (j == 0) {
        for (int k = 0; k < D; k++) {
            _smem_O[k] = 0.0f;
        }
    }
    __syncthreads();
    
    // Accumulate softmax_val * V[b, h, j, :] into smem_O
    // V[b, h, j, :] is at V_ptr
    // Use float4 for vectorized accumulation
    #pragma unroll
    for (int k = 0; k < D/4; k++) {
        float4 v_val = *((const float4*)(V_ptr + k*4));
        float4 o_val = *((float4*)(_smem_O + k*4));
        o_val.x += softmax_val * v_val.x;
        o_val.y += softmax_val * v_val.y;
        o_val.z += softmax_val * v_val.z;
        o_val.w += softmax_val * v_val.w;
        *((float4*)(_smem_O + k*4)) = o_val;
    }
    __syncthreads();
    
    // Write smem_O to global memory O[b, h, i, :]
    if (j == 0) {
        float* O_ptr = O + b * H * S * D + h * S * D + i * D;
        #pragma unroll
        for (int k = 0; k < D/4; k++) {
            *((float4*)(O_ptr + k*4)) = *((const float4*)(_smem_O + k*4));
        }
    }
}

torch::Tensor fused_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    auto B = Q.size(0);
    auto H = Q.size(1);
    auto S = Q.size(2);
    auto D = Q.size(3);
    
    auto O = torch::zeros_like(Q);
    
    const float scale = 1.0f / sqrtf((float)D);
    
    const int block_size = S; // One thread per K index j
    const int grid_size = B * H * S; // One block per (b, h, i)
    
    // Shared memory size: D (Q) + S (logits) + S (exp) + D (O)
    size_t smem_size = (2 * D + 2 * S) * sizeof(float);
    
    fused_attention_kernel<<<grid_size, block_size, smem_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(),
        B, H, S, D, scale
    );
    
    return O;
}
"""

fused_attention_cpp_source = (
    "torch::Tensor fused_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V);"
)

# Compile the inline CUDA code for fused attention
fused_attention = load_inline(
    name="fused_attention",
    cpp_sources=fused_attention_cpp_source,
    cuda_sources=fused_attention_source,
    functions=["fused_attention_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.fused_attention = fused_attention

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        out = self.fused_attention.fused_attention_cuda(Q, K, V)
        return out