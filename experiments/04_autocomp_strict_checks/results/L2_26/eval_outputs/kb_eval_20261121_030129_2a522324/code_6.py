import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_and_activation_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;

    int64_t num_blocks = num_elements / 8;
    
    // Vectorized processing for aligned 8-element chunks using two float4 loads
    for (int64_t i = idx * 8; i < num_blocks * 8; i += stride * 8) {
        float4 v1a = reinterpret_cast<const float4*>(x)[i / 4];
        float4 v1b = reinterpret_cast<const float4*>(x)[i / 4 + 1];
        float4 v2a = reinterpret_cast<const float4*>(add_input)[i / 4];
        float4 v2b = reinterpret_cast<const float4*>(add_input)[i / 4 + 1];
        
        float4 res_a, res_b;
        
        // Process first float4
        float val_x = v1a.x + v2a.x;
        float val_y = v1a.y + v2a.y;
        float val_z = v1a.z + v2a.z;
        float val_w = v1a.w + v2a.w;
        
        res_a.x = val_x * val_x * fmaxf(0.0f, fminf(val_x + 3.0f, 6.0f)) / 6.0f;
        res_a.y = val_y * val_y * fmaxf(0.0f, fminf(val_y + 3.0f, 6.0f)) / 6.0f;
        res_a.z = val_z * val_z * fmaxf(0.0f, fminf(val_z + 3.0f, 6.0f)) / 6.0f;
        res_a.w = val_w * val_w * fmaxf(0.0f, fminf(val_w + 3.0f, 6.0f)) / 6.0f;
        
        // Process second float4
        val_x = v1b.x + v2b.x;
        val_y = v1b.y + v2b.y;
        val_z = v1b.z + v2b.z;
        val_w = v1b.w + v2b.w;
        
        res_b.x = val_x * val_x * fmaxf(0.0f, fminf(val_x + 3.0f, 6.0f)) / 6.0f;
        res_b.y = val_y * val_y * fmaxf(0.0f, fminf(val_y + 3.0f, 6.0f)) / 6.0f;
        res_b.z = val_z * val_z * fmaxf(0.0f, fminf(val_z + 3.0f, 6.0f)) / 6.0f;
        res_b.w = val_w * val_w * fmaxf(0.0f, fminf(val_w + 3.0f, 6.0f)) / 6.0f;
        
        reinterpret_cast<float4*>(out)[i / 4] = res_a;
        reinterpret_cast<float4*>(out)[i / 4 + 1] = res_b;
    }
    
    // Scalar processing for remaining elements
    int64_t start_scalar = num_blocks * 8;
    for (int64_t i = start_scalar + idx; i < num_elements; i += stride) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out[i] = val * val * relu6 / 6.0f;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    if (num_elements == 0) return out;
    
    int threads = 256;
    // Increased block limit to fully utilize A100's 108 SMs
    int blocks = (num_elements + 255) / 256;
    
    fused_add_and_activation_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_and_activation", &fused_add_and_activation, "Fused add and activation with wider vectorization");
}
"""

cpp_sources = []

# Compile the optimized fused vectorized kernel
_fused_kernel = load_inline(
    name='fused_add_activation_opt',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew using wider `float4` vectorization (processing 8 elements per iteration)
    to reduce loop overhead and improve instruction throughput on the A100. 
    The kernel now loads/stores two float4 per iteration, effectively widening vectorization
    while preserving exact mathematical equivalence.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution.
        Returns:
            torch.Tensor: Output tensor after fused addition and custom activation.
        """
        x = self.conv_transpose(x)
        x = self.fused_op(x, add_input)
        return x
