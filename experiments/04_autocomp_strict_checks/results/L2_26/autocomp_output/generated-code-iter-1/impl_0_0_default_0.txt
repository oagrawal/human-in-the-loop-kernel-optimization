import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA source implementing the fused addition and activation
cuda_source = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ inline float fused_hardswish_mul(float x) {
    // hardswish(x) = x * relu6(x + 3) / 6
    // We compute x * hardswish(x) = x^2 * relu6(x + 3) / 6
    float x_plus_3 = x + 3.0f;
    float clipped = fminf(fmaxf(x_plus_3, 0.0f), 6.0f);
    return x * x * clipped / 6.0f;
}

__global__ void fused_add_activation_kernel(
    const float* conv_out,
    const float* add_input,
    float* out,
    int total_elements) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total_elements; i += stride) {
        float val = conv_out[i] + add_input[i];
        out[i] = fused_hardswish_mul(val);
    }
}

torch::Tensor fused_add_activation(torch::Tensor conv_out, torch::Tensor add_input) {
    TORCH_CHECK(conv_out.is_cuda(), "conv_out must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(conv_out.sizes() == add_input.sizes(), "Input tensors must have identical shapes");

    auto out = torch::empty_like(conv_out);
    int total_elements = conv_out.numel();
    if (total_elements == 0) return out;

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_add_activation_kernel<<<grid_size, block_size>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        out.data_ptr<float>(),
        total_elements
    );

    return out;
}
"""

cpp_source = ""

# Load the custom CUDA extension
fused_ops = torch.utils.cpp_extension.load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_add_activation"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized with a fused CUDA kernel for residual addition and activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
        """
        # Step 1: Transposed convolution (leverages highly optimized cuDNN backend)
        conv_out = self.conv_transpose(x)
        
        # Step 2: Fused residual addition and custom activation
        # Eliminates intermediate memory allocation and reduces global memory bandwidth pressure
        out = fused_ops.fused_add_activation(conv_out, add_input)
        return out


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W, device='cuda'), 
            torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride, device='cuda')]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
