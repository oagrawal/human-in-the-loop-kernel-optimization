import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_and_activation_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    
    int64_t num_float4 = num_elements / 4;
    int64_t i = idx * 4;
    
    // Process elements in groups of 4 (float4) to maximize memory bandwidth
    for (; i < num_float4 * 4; i += stride * 4) {
        // Vectorized coalesced loads
        float4 x_val = reinterpret_cast<const float4*>(x)[i/4];
        float4 add_val = reinterpret_cast<const float4*>(add_input)[i/4];
        
        float4 out_val;
        
        // Compute fused operation for each lane
        float v0 = x_val.x + add_val.x;
        float r0 = fmaxf(0.0f, fminf(v0 + 3.0f, 6.0f));
        out_val.x = v0 * (v0 * r0 / 6.0f);
        
        float v1 = x_val.y + add_val.y;
        float r1 = fmaxf(0.0f, fminf(v1 + 3.0f, 6.0f));
        out_val.y = v1 * (v1 * r1 / 6.0f);
        
        float v2 = x_val.z + add_val.z;
        float r2 = fmaxf(0.0f, fminf(v2 + 3.0f, 6.0f));
        out_val.z = v2 * (v2 * r2 / 6.0f);
        
        float v3 = x_val.w + add_val.w;
        float r3 = fmaxf(0.0f, fminf(v3 + 3.0f, 6.0f));
        out_val.w = v3 * (v3 * r3 / 6.0f);
        
        // Vectorized coalesced store
        reinterpret_cast<float4*>(out)[i/4] = out_val;
    }
    
    // Handle remaining elements that don't fit in a float4 group
    for (int64_t i = num_float4 * 4 + idx; i < num_elements; i += stride) {
        float v = x[i] + add_input[i];
        float r = fmaxf(0.0f, fminf(v + 3.0f, 6.0f));
        out[i] = v * (v * r / 6.0f);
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
    m.def("fused_add_and_activation", &fused_add_and_activation, "Fused add and hardswish multiplication");
}
"""

cpp_sources = []

# Compile the fused kernel once at module level
_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a 3D transposed convolution, fuses the addition 
    and custom HardSwish multiplication into a single CUDA kernel to reduce global 
    memory passes and kernel launch overhead.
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
        x = self.fused_op(x, add_input)
        return x
