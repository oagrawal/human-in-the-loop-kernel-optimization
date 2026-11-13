import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for the fused operations
# This kernel performs: MeanPool (over depth) + AddBias + Softmax (over channels) + Tanh + Scale
fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Kernel to perform MeanPool over depth, AddBias, Softmax over channels, Tanh, and Scaling
__global__ void fused_pool_softmax_tanh_scale_kernel(
    const float* conv_out,      // Input from ConvTranspose: (B, C, D, H, W)
    const float* bias,          // Bias: (1, C, 1, 1, 1) -> accessible as ptr[c]
    float* out,                 // Output: (B, C, 1, H, W)
    int B,                      // Batch size
    int C,                      // Channels
    int D,                      // Depth
    int H,                      // Height
    int W,                      // Width
    float scaling_factor        // Scaling factor
) {
    // Each block handles one spatial location (h, w) for a specific batch item b
    // Grid size: B * H * W
    // Block size: C (64)
    
    int b_idx = blockIdx.x / (H * W);
    int hw_idx = blockIdx.x % (H * W);
    int h_idx = hw_idx / W;
    int w_idx = hw_idx % W;
    
    int c_idx = threadIdx.x;
    
    // Shared memory for values to perform softmax reduction
    extern __shared__ float shared_vals[];
    
    // 1. Compute Mean over Depth (D) for the current channel c_idx
    float sum = 0.0f;
    // Strides for conv_out: (C*D*H*W, D*H*W, H*W, W, 1)
    int base_idx = b_idx * C * D * H * W + c_idx * D * H * W + h_idx * W + w_idx;
    
    for (int d = 0; d < D; ++d) {
        sum += conv_out[base_idx + d * H * W];
    }
    
    float mean_val = sum / (float)D;
    
    // 2. Add Bias
    // Bias shape (1, C, 1, 1, 1), contiguous, so bias[c] is correct
    mean_val += bias[c_idx];
    
    // Store in shared memory for softmax
    shared_vals[c_idx] = mean_val;
    __syncthreads();
    
    // 3. Softmax over Channels (C)
    // Find max
    float max_val = -INFINITY;
    for (int i = 0; i < C; ++i) {
        if (shared_vals[i] > max_val) {
            max_val = shared_vals[i];
        }
    }
    
    // Compute sum of exp
    float sum_exp = 0.0f;
    for (int i = 0; i < C; ++i) {
        sum_exp += expf(shared_vals[i] - max_val);
    }
    
    // Compute softmax value for current thread
    float softmax_val = expf(shared_vals[c_idx] - max_val) / sum_exp;
    
    // 4. Tanh activation
    float tanh_val = tanhf(softmax_val);
    
    // 5. Scaling
    float final_val = tanh_val * scaling_factor;
    
    // Write to output
    // Output shape (B, C, 1, H, W), strides (C*H*W, H*W, H*W, W, 1)
    // Note: Dim 2 is size 1, so index is 0
    int out_idx = b_idx * C * H * W + c_idx * H * W + h_idx * W + w_idx;
    out[out_idx] = final_val;
}

torch::Tensor fused_pool_softmax_tanh_scale_cuda(
    torch::Tensor conv_out,
    torch::Tensor bias,
    float scaling_factor
) {
    auto B = conv_out.size(0);
    auto C = conv_out.size(1);
    auto D = conv_out.size(2);
    auto H = conv_out.size(3);
    auto W = conv_out.size(4);
    
    auto out = torch::zeros({B, C, 1, H, W}, conv_out.options());
    
    const int block_size = 64; // C is 64
    const int grid_size = B * H * W;
    
    // Shared memory size: C floats
    const int shared_mem_size = C * sizeof(float);
    
    fused_pool_softmax_tanh_scale_kernel<<<grid_size, block_size, shared_mem_size>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, D, H, W, scaling_factor
    );
    
    return out;
}
"""

fused_ops_cpp_source = (
    "torch::Tensor fused_pool_softmax_tanh_scale_cuda(torch::Tensor conv_out, torch::Tensor bias, float scaling_factor);"
)

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_pool_softmax_tanh_scale_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor) -> None:
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # 1. Transposed 3D convolution (Native PyTorch for performance)
        x = self.conv_transpose(x)                            # (B, C, D, H, W)
        
        # 2. Fused operations: MeanPool + AddBias + Softmax + Tanh + Scale
        # This custom kernel avoids writing the intermediate tensor and performs reductions in shared memory
        x = fused_ops.fused_pool_softmax_tanh_scale_cuda(x, self.bias, self.scaling_factor)
        
        return x