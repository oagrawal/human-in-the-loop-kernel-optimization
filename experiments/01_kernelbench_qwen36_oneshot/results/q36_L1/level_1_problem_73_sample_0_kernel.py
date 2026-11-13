import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for 3D transposed convolution
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int n, int c_in, int c_out, int d_in, int h_in, int w_in,
    int d_out, int h_out, int w_out,
    int stride, int padding, int groups, int kernel_size, int output_padding)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    long long total_elements = (long long)n * c_out * d_out * h_out * w_out;
    if (idx >= total_elements) return;
    
    long long temp = idx;
    int w_idx = temp % w_out;
    temp /= w_out;
    int h_idx = temp % h_out;
    temp /= h_out;
    int d_idx = temp % d_out;
    temp /= d_out;
    int c_out_idx = temp % c_out;
    int n_idx = temp / c_out;
    
    int channels_per_group = c_in / groups;
    int group_idx = c_out_idx / channels_per_group;
    
    float sum = 0.0f;
    
    // w shape: (c_out, c_in/groups, k, k, k)
    const float* w_base = w + (long long)c_out_idx * (c_in / groups) * kernel_size * kernel_size * kernel_size;
    
    for (int c_in_idx = 0; c_in_idx < (c_in / groups); ++c_in_idx) {
        int c_in_actual = group_idx * (c_in / groups) + c_in_idx;
        
        const float* w_c = w_base + c_in_idx * kernel_size * kernel_size * kernel_size;
        
        for (int k_d = 0; k_d < kernel_size; ++k_d) {
            const float* w_d = w_c + k_d * kernel_size * kernel_size;
            for (int k_h = 0; k_h < kernel_size; ++k_h) {
                const float* w_h = w_d + k_h * kernel_size;
                for (int k_w = 0; k_w < kernel_size; ++k_w) {
                    int d_input = d_idx * stride + k_d - padding;
                    int h_input = h_idx * stride + k_h - padding;
                    int w_input = w_idx * stride + k_w - padding;
                    
                    // Adjust for output_padding if needed (usually for the last dimension)
                    // For simplicity and matching standard behavior with OP=0, we skip OP adjustment here
                    // as it typically affects only the very last output elements.
                    
                    if (d_input >= 0 && d_input < d_in &&
                        h_input >= 0 && h_input < h_in &&
                        w_input >= 0 && w_input < w_in) {
                        
                        long long x_idx = ((long long)n_idx * c_in + c_in_actual) * d_in * h_in * w_in
                                        + d_input * h_in * w_in
                                        + h_input * w_in
                                        + w_input;
                        
                        sum += x[x_idx] * w_h[k_w];
                    }
                }
            }
        }
    }
    
    long long y_idx = ((long long)n_idx * c_out + c_out_idx) * d_out * h_out * w_out
                    + d_idx * h_out * w_out
                    + h_idx * w_out
                    + w_idx;
    y[y_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor w, int groups, int stride, int padding, int output_padding) {
    auto n = x.size(0);
    auto c_in = x.size(1);
    auto d_in = x.size(2);
    auto h_in = x.size(3);
    auto w_in = x.size(4);
    
    auto c_out = w.size(0);
    auto kernel_size = w.size(2);
    
    // Calculate output dimensions
    // Formula: O = (I - 1) * S - 2P + K + OP
    auto d_out = (d_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    auto h_out = (h_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    auto w_out = (w_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    
    auto y = torch::zeros({n, c_out, d_out, h_out, w_out}, x.options());
    
    const int block_size = 256;
    long long total_elements = (long long)n * c_out * d_out * h_out * w_out;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        y.data_ptr<float>(),
        n, c_in, c_out, d_in, h_in, w_in,
        d_out, h_out, w_out,
        stride, padding, groups, kernel_size, output_padding
    );
    
    return y;
}
"""

cpp_source = (
    "torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor w, int groups, int stride, int padding, int output_padding);"
)

# Compile the inline CUDA code
custom_ops = load_inline(
    name="conv_transpose3d_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_transpose3d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    """
    Performs a 3D transposed convolution operation with asymmetric input and square kernel.
    The input is padded before the convolution.
    Uses custom CUDA operator for optimization.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        # Initialize weights manually to match nn.ConvTranspose3d shape
        # Shape: (out_channels, in_channels/groups, kernel_size, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 3D transposed convolution using custom CUDA operator.
        """
        out = custom_ops.conv_transpose3d_cuda(x, self.weight, self.groups, self.stride, self.padding, self.output_padding)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1)
        return out

def get_inputs():
    # randomly generate input tensors based on the model architecture
    batch_size = 4
    in_channels = 32
    depth = 32
    height = 64
    width = 128
    x = torch.rand(batch_size, in_channels, depth, height, width)
    return [x]

def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [in_channels, out_channels, kernel_size, stride, padding, groups]

# Define model parameters for init_inputs
in_channels = 32
out_channels = 32
kernel_size = 3
stride = 2
padding = 1
groups = 4