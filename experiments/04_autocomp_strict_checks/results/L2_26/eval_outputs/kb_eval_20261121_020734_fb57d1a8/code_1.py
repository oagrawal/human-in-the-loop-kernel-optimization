import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>

__global__ void fused_add_and_activation_kernel(const float* x, const float* add_input, float* out, int64_t num_elements) {
    int64_t base_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (base_idx >= num_elements) return;
    
    int64_t num_elements_4 = num_elements / 4;
    
    // Cast to float4 pointers for vectorized memory access
    const float4* x_ptr = reinterpret_cast<const float4*>(x);
    const float4* add_ptr = reinterpret_cast<const float4*>(add_input);
    float4* out_ptr = reinterpret_cast<float4*>(out);
    
    int64_t step = (int64_t)blockDim.x * gridDim.x;
    
    // Vectorized processing for aligned chunks of 4 elements
    for (int64_t i = base_idx; i < num_elements_4; i += step) {
        float4 x_val = x_ptr[i];
        float4 add_val = add_ptr[i];
        float4 out_val;
        
        // Lane 0
        float val = x_val.x + add_val.x;
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out_val.x = val * val * relu6 / 6.0f;
        
        // Lane 1
        val = x_val.y + add_val.y;
        relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out_val.y = val * val * relu6 / 6.0f;
        
        // Lane 2
        val = x_val.z + add_val.z;
        relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out_val.z = val * val * relu6 / 6.0f;
        
        // Lane 3
        val = x_val.w + add_val.w;
        relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out_val.w = val * val * relu6 / 6.0f;
        
        out_ptr[i] = out_val;
    }
    
    // Handle tail elements where num_elements is not divisible by 4
    if (base_idx >= num_elements_4) {
        int64_t idx_scalar = base_idx;
        float val = x[idx_scalar] + add_input[idx_scalar];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out[idx_scalar] = val * val * relu6 / 6.0f;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    
    fused_add_and_activation_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_and_activation", &fused_add_and_activation, "Fused add and hardswish multiplication with vectorization");
}
"""

cpp_sources = []

# Compile the fused kernel once at module level
_fused_kernel = load_inline(
    name='fused_add_activation_vec',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a 3D transposed convolution, fuses the addition 
    and custom HardSwish multiplication into a single CUDA kernel to reduce global 
    memory passes and kernel launch overhead. Vectorized memory accesses are used
    to maximize memory bandwidth utilization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Kept for semantic equivalence with original signature
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # Bind the fused CUDA operation
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused addition and custom activation.
        """
        x = self.conv_transpose(x)
        # Single-pass fused kernel replaces separate add and activation operations
        # Vectorized kernel reduces memory transactions by 4x
        x = self.fused_op(x, add_input)
        return x
