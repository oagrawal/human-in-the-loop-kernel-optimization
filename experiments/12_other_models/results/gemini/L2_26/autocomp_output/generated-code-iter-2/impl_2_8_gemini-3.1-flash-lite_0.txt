import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused bias addition, element-wise addition, and hardswish activation.
# Fused Operation: (conv_out + bias + add_input) * Hardswish(conv_out + bias + add_input)
# The kernel is designed to work efficiently with the NHWC (channels_last_3d) layout.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float compute_fused_val(float val) {
    float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
    return val * val * relu6 * (1.0f / 6.0f);
}

__global__ void fused_add_bias_hardswish_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    const float* __restrict__ add_input,
    float* __restrict__ output,
    int N,
    int out_channels) {

    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;

    if (idx + 3 < N) {
        // Use vectorized loading for memory bandwidth efficiency (loading 4 floats at once)
        float4 conv_val = reinterpret_cast<const float4*>(conv_out + idx)[0];
        float4 add_val = reinterpret_cast<const float4*>(add_input + idx)[0];
        
        // Add bias based on the current channel index.
        // In NHWC layout, the last dimension is channels, so channel index = (global_index % num_channels).
        float b0 = bias[(idx + 0) % out_channels];
        float b1 = bias[(idx + 1) % out_channels];
        float b2 = bias[(idx + 2) % out_channels];
        float b3 = bias[(idx + 3) % out_channels];
        
        float4 out_val;
        out_val.x = compute_fused_val(conv_val.x + b0 + add_val.x);
        out_val.y = compute_fused_val(conv_val.y + b1 + add_val.y);
        out_val.z = compute_fused_val(conv_val.z + b2 + add_val.z);
        out_val.w = compute_fused_val(conv_val.w + b3 + add_val.w);
        
        reinterpret_cast<float4*>(output + idx)[0] = out_val;
    } else {
        // Handle remainder for non-multiple-of-4 sizes
        for (int i = idx; i < N; ++i) {
            float val = conv_out[i] + bias[i % out_channels] + add_input[i];
            output[i] = compute_fused_val(val);
        }
    }
}

torch::Tensor fused_add_bias_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input) {
    // Ensure inputs are contiguous in memory to satisfy alignment requirements for float4
    auto conv_out_contig = conv_out.contiguous();
    auto add_input_contig = add_input.contiguous();
    
    auto output = torch::empty_like(conv_out_contig);
    int N = conv_out_contig.numel();
    int out_channels = bias.numel();
    
    // Configure launch parameters: 256 threads per block, processing 4 elements per thread.
    const int threads = 256;
    const int blocks = (N / 4 + threads - 1) / threads;
    
    fused_add_bias_hardswish_kernel<<<blocks, threads>>>(
        conv_out_contig.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        out_channels);
        
    return output;
}
"""

cpp_source = "torch::Tensor fused_add_bias_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input);"

# Compile the inline CUDA kernel
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_bias_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math'],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Disable bias in conv_transpose, we'll add it in the fused kernel manually to fuse operations.
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        # Convert inputs to channels_last_3d (NHWC) format to avoid layout conversions.
        # This keeps the data in NHWC layout throughout the pipeline,
        # ensuring the convolution and our custom fused kernel operate without memory format overheads.
        x = x.to(memory_format=torch.channels_last_3d)
        add_input = add_input.to(memory_format=torch.channels_last_3d)
        
        # Perform 3D transposed convolution
        x = self.conv_transpose(x)
        
        # Apply the fused CUDA kernel, incorporating bias addition, input addition, and hardswish.
        # We pass the flattened bias tensor (size: out_channels) to be added at each channel.
        x = fused_ops.fused_add_bias_hardswish_cuda(x, self.bias.flatten(), add_input)
        return x
