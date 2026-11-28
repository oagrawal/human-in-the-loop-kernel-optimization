import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source with the fused bias+add+hardswish kernel
# The original operation: (conv + bias + add_input) * Hardswish(conv + bias + add_input)
# Which simplifies to: val * val * ReLU6(val + 3) / 6
# where ReLU6(x) = min(max(x, 0), 6)

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>

__device__ __forceinline__ float compute_fused_val(float val) {
    float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
    // Hardswish is defined as: x * ReLU6(x + 3) / 6
    // The fused operation: val * Hardswish(val)
    // = val * (val * ReLU6(val + 3) / 6)
    // = val * val * ReLU6(val + 3) / 6
    return val * val * relu6 * (1.0f / 6.0f);
}

__global__ void fused_bias_add_hardswish_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    const float* __restrict__ add_input,
    float* __restrict__ output,
    int N, int C, int spatial_size) {

    // Process 4 elements per thread using float4 for vectorized memory access
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;

    if (idx + 3 < N) {
        float4 conv_val = reinterpret_cast<const float4*>(conv_out + idx)[0];
        float4 add_val = reinterpret_cast<const float4*>(add_input + idx)[0];
        
        // Calculate channel index for the float4 group. 
        // Since spatial_size (D*H*W) is a multiple of 4,
        // all 4 elements in the float4 vector belong to the same channel.
        int c = (idx / spatial_size) % C;
        float b = bias[c];
        
        float4 out_val;
        out_val.x = compute_fused_val(conv_val.x + add_val.x + b);
        out_val.y = compute_fused_val(conv_val.y + add_val.y + b);
        out_val.z = compute_fused_val(conv_val.z + add_val.z + b);
        out_val.w = compute_fused_val(conv_val.w + add_val.w + b);
        
        reinterpret_cast<float4*>(output + idx)[0] = out_val;
    } else {
        // Handle remainder for non-multiple-of-4 sizes
        for (int i = idx; i < N; ++i) {
            int c = (i / spatial_size) % C;
            float val = conv_out[i] + add_input[i] + bias[c];
            output[i] = compute_fused_val(val);
        }
    }
}

torch::Tensor fused_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input) {
    auto output = torch::empty_like(conv_out);
    int N = conv_out.numel();
    int C = conv_out.size(1);
    // Calculate spatial size (D*H*W)
    int spatial_size = N / (conv_out.size(0) * C);
    
    const int threads = 256;
    const int blocks = (N / 4 + threads - 1) / threads;
    
    fused_bias_add_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, spatial_size);
        
    return output;
}
"""

cpp_source = "torch::Tensor fused_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input);"

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_bias_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math'],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # ConvTranspose3d must have bias=False because we manually add it in the fused kernel
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        # Transposed convolution without internal bias
        x = self.conv_transpose(x)
        # Fuse manual bias, add_input, and hardswish activation
        # Contiguity is ensured to satisfy alignment requirements for float4
        x = fused_ops.fused_bias_add_hardswish_cuda(
            x.contiguous(), 
            self.bias.view(-1).contiguous(), 
            add_input.contiguous()
        )
        return x

def get_inputs():
    batch_size = 128
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 16, 16
    stride = 2
    # The output size of ConvTranspose3d with given params:
    # (D-1)*stride - 2*padding + kernel_size + output_padding
    # = (16-1)*2 - 2*1 + 3 + 1 = 30 - 2 + 4 = 32
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(), 
            torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()]

def get_init_inputs():
    in_channels = 32
    out_channels = 64
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (out_channels, 1, 1, 1, 1)
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
