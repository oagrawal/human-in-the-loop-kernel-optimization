import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Optimization 11 preserved: Precompute reciprocal to substitute division with multiplication
constexpr float INV6 = 0.16666666666666666f;

__global__ void fused_add_and_activation_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ add_input, 
    float* __restrict__ out, 
    int64_t num_elements) {
    
    // Optimization 8: Memory Coalescing via Vectorized Access
    // Process 4 elements (128-bit) per thread per iteration
    int64_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_vecs = (num_elements + 3) / 4;
    
    // Grid-stride loop over vectors
    for (int64_t v = idx4; v < total_vecs; v += blockDim.x * gridDim.x) {
        // Coalesced 128-bit loads
        // PyTorch tensors are guaranteed to be 16-byte aligned
        const float4* x_ptr = reinterpret_cast<const float4*>(x);
        const float4* add_ptr = reinterpret_cast<const float4*>(add_input);
        float4* out_ptr = reinterpret_cast<float4*>(out);
        
        float4 x_vec = x_ptr[v];
        float4 add_vec = add_ptr[v];
        float4 out_vec;
        
        // Unrolled lane processing for maximum instruction throughput
        // Lane 0
        {
            int64_t idx = v * 4;
            if (idx < num_elements) {
                float val = x_vec.x + add_vec.x;
                float r = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
                out_vec.x = val * (val * r * INV6);
            } else {
                out_vec.x = 0.0f;
            }
        }
        // Lane 1
        {
            int64_t idx = v * 4 + 1;
            if (idx < num_elements) {
                float val = x_vec.y + add_vec.y;
                float r = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
                out_vec.y = val * (val * r * INV6);
            } else {
                out_vec.y = 0.0f;
            }
        }
        // Lane 2
        {
            int64_t idx = v * 4 + 2;
            if (idx < num_elements) {
                float val = x_vec.z + add_vec.z;
                float r = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
                out_vec.z = val * (val * r * INV6);
            } else {
                out_vec.z = 0.0f;
            }
        }
        // Lane 3
        {
            int64_t idx = v * 4 + 3;
            if (idx < num_elements) {
                float val = x_vec.w + add_vec.w;
                float r = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
                out_vec.w = val * (val * r * INV6);
            } else {
                out_vec.w = 0.0f;
            }
        }
        
        // Coalesced 128-bit store
        out_ptr[v] = out_vec;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    int64_t total_vecs = (num_elements + 3) / 4;
    
    int threads = 256;
    int blocks = (total_vecs + threads - 1) / threads;
    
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
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a 3D transposed convolution, fuses the addition 
    and custom HardSwish multiplication into a single CUDA kernel.
    Optimization 8 applied: Memory Coalescing via vectorized float4 loads/stores 
    to maximize global memory bandwidth utilization on A100.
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
