import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for transposed 1D convolution
# Optimized for FP32 precision and groups=1
conv_transpose1d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose1d_kernel(const float* x, const float* weight, float* y,
                                        int N, int C_in, int L_in, int C_out, int K,
                                        int stride, int padding, int output_padding, int L_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * L_out;
    
    if (idx >= total_elements) return;

    // Calculate indices for output tensor
    int l_out = idx % L_out;
    int temp = idx / L_out;
    int c_out = temp % C_out;
    int n = temp / C_out;

    float sum = 0.0f;
    
    // Base input index calculation
    // Formula: l_in = l_out / stride - padding - k
    int l_in_base = l_out / stride - padding;

    // Iterate over kernel size and input channels (assuming groups=1)
    for (int k = 0; k < K; ++k) {
        int l_in = l_in_base - k;
        
        // Check bounds for input length
        if (l_in >= 0 && l_in < L_in) {
            // Access input and weight
            // x is contiguous: [N, C_in, L_in]
            // weight is contiguous: [C_out, C_in, K]
            sum += x[n * C_in * L_in + l_in] * weight[c_out * C_in * K + k];
        }
    }
    
    y[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(torch::Tensor x, torch::Tensor weight, int stride, int padding, int output_padding) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto L_in = x.size(2);
    
    auto C_out = weight.size(0);
    auto K = weight.size(2);
    
    // Calculate output length
    int L_out = (L_in - 1) * stride - 2 * padding + K + output_padding;
    
    auto y = torch::zeros({N, C_out, L_out}, x.options());
    
    const int block_size = 256;
    int total_elements = N * C_out * L_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv_transpose1d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), 
        weight.data_ptr<float>(), 
        y.data_ptr<float>(),
        N, C_in, L_in, C_out, K,
        stride, padding, output_padding, L_out
    );
    
    return y;
}
"""

conv_transpose1d_cpp_source = (
    "torch::Tensor conv_transpose1d_cuda(torch::Tensor x, torch::Tensor weight, int stride, int padding, int output_padding);"
)

# Compile the inline CUDA code
conv_transpose1d = load_inline(
    name="conv_transpose1d",
    cpp_sources=conv_transpose1d_cpp_source,
    cuda_sources=conv_transpose1d_source,
    functions=["conv_transpose1d_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Store parameters for forward pass
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        # Initialize weight
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use custom CUDA operator
        out = conv_transpose1d.conv_transpose1d_cuda(x, self.weight, self.stride, self.padding, self.output_padding)
        
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
            
        return out