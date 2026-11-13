import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

// Kernel for fused instance norm, mul, clamp, mul
__global__ void fused_norm_mul_clamp_mul_kernel(
    const float* x, 
    const float* multiplier, 
    float* out, 
    int N, int C, int D, int H, int W, 
    float clamp_min, float clamp_max,
    const float* weight, const float* bias) {
    
    int idx = blockIdx.x;
    int n = idx / C;
    int c = idx % C;
    
    int spatial_size = D * H * W;
    
    // Shared memory for reduction
    extern __shared__ float shared_mem[];
    float* sdata = shared_mem;
    
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;
    
    // Compute mean and variance using block reduction
    for (int i = tid; i < spatial_size; i += num_threads) {
        float val = x[(n * C + c) * spatial_size + i];
        local_sum += val;
        local_sum_sq += val * val;
    }
    
    sdata[tid] = local_sum;
    sdata[tid + num_threads] = local_sum_sq;
    __syncthreads();
    
    // Parallel reduction within block
    for (int s = num_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
            sdata[tid + num_threads] += sdata[tid + s + num_threads];
        }
        __syncthreads();
    }
    
    float mean = sdata[0] / spatial_size;
    float var = sdata[num_threads] / spatial_size - mean * mean;
    float inv_std = rsqrtf(var + 1e-5f);
    
    // Second pass: normalize and apply operations
    float m_val = multiplier[c];
    float w_val = weight ? weight[c] : 1.0f;
    float b_val = bias ? bias[c] : 0.0f;
    
    for (int i = tid; i < spatial_size; i += num_threads) {
        float val = x[(n * C + c) * spatial_size + i];
        
        // Normalize
        float norm_val = (val - mean) * inv_std;
        
        // Apply multiplier from before norm (equivalent to mul after norm due to linearity)
        float mul1_val = norm_val * m_val;
        
        // Apply affine transformation from InstanceNorm
        float affine_val = mul1_val * w_val + b_val;
        
        // Clamp
        float clamp_val = fmaxf(fminf(affine_val, clamp_max), clamp_min);
        
        // Apply multiplier from after clamp
        float out_val = clamp_val * m_val;
        
        out[(n * C + c) * spatial_size + i] = out_val;
    }
}

// Kernel for max reduction over channels
__global__ void max_reduction_kernel(
    const float* x, 
    float* out, 
    int N, int C, int D, int H, int W) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * D * H * W;
    
    if (idx < total_elements) {
        int n = idx / (D * H * W);
        int d = (idx / (H * W)) % D;
        int h = (idx / W) % H;
        int w = idx % W;
        
        float max_val = -FLT_MAX;
        for (int c = 0; c < C; ++c) {
            float val = x[(((n * C + c) * D + d) * H + h) * W + w];
            if (val > max_val) max_val = val;
        }
        out[idx] = max_val;
    }
}

torch::Tensor fused_norm_mul_clamp_mul_cuda(
    torch::Tensor x, 
    torch::Tensor multiplier, 
    torch::Tensor weight, 
    torch::Tensor bias, 
    float clamp_min, 
    float clamp_max) {
    
    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    
    auto out = torch::zeros_like(x);
    
    const int block_size = 256;
    const int grid_size = N * C;
    size_t shared_mem_size = 2 * block_size * sizeof(float);
    
    fused_norm_mul_clamp_mul_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), 
        multiplier.data_ptr<float>(), 
        out.data_ptr<float>(), 
        N, C, D, H, W, 
        clamp_min, clamp_max,
        weight.data_ptr<float>(), 
        bias.data_ptr<float>()
    );
    
    return out;
}

torch::Tensor max_reduction_cuda(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    
    auto out = torch::empty({N, D, H, W}, x.options());
    
    const int block_size = 256;
    int total_elements = N * D * H * W;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    
    max_reduction_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), 
        out.data_ptr<float>(), 
        N, C, D, H, W
    );
    
    return out;
}
"""

cuda_cpp_source = """
torch::Tensor fused_norm_mul_clamp_mul_cuda(
    torch::Tensor x, 
    torch::Tensor multiplier, 
    torch::Tensor weight, 
    torch::Tensor bias, 
    float clamp_min, 
    float clamp_max);

torch::Tensor max_reduction_cuda(torch::Tensor x);
"""

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cuda_cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_norm_mul_clamp_mul_cuda", "max_reduction_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Optimized model with custom CUDA operators for fused operations and reduction.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # Convolution remains as PyTorch operation (cuDNN optimized)
        x = self.conv(x)
        
        # Fused operation: InstanceNorm + Mul + Clamp + Mul
        # Extract affine parameters from InstanceNorm
        weight = self.instance_norm.weight
        bias = self.instance_norm.bias
        
        # Apply fused kernel
        x = fused_ops.fused_norm_mul_clamp_mul_cuda(
            x, 
            self.multiplier, 
            weight, 
            bias, 
            self.clamp_min, 
            self.clamp_max
        )
        
        # Fused max reduction over channels
        x = fused_ops.max_reduction_cuda(x)
        
        return x


def get_inputs():
    # Randomly generate input tensors based on the model architecture
    batch_size = 128
    in_channels = 3
    depth, height, width = 16, 32, 32
    x = torch.rand(batch_size, in_channels, depth, height, width).cuda()
    return [x]


def get_init_inputs():
    # Randomly generate tensors required for initialization based on the model architecture
    in_channels = 3
    out_channels = 16
    kernel_size = 3
    multiplier_shape = (out_channels, 1, 1, 1)
    clamp_min = -1.0
    clamp_max = 1.0
    return [in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max]