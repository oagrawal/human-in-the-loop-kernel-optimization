import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_and_activation_kernel(const float* x, const float* add_input, float* out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    
    int64_t num_vectors = num_elements / 4;
    constexpr float INV6 = 0.16666666666666666f;
    
    // Vectorized processing using float4 for coalesced memory access
    for (int64_t i = idx; i < num_vectors; i += stride) {
        float4 x_val = reinterpret_cast<const float4*>(x)[i];
        float4 add_val = reinterpret_cast<const float4*>(add_input)[i];
        
        float4 sum;
        sum.x = x_val.x + add_val.x;
        sum.y = x_val.y + add_val.y;
        sum.z = x_val.z + add_val.z;
        sum.w = x_val.w + add_val.w;
        
        float4 relu6;
        relu6.x = fmaxf(0.0f, fminf(sum.x + 3.0f, 6.0f));
        relu6.y = fmaxf(0.0f, fminf(sum.y + 3.0f, 6.0f));
        relu6.z = fmaxf(0.0f, fminf(sum.z + 3.0f, 6.0f));
        relu6.w = fmaxf(0.0f, fminf(sum.w + 3.0f, 6.0f));
        
        float4 hardswish_val;
        hardswish_val.x = sum.x * relu6.x * INV6;
        hardswish_val.y = sum.y * relu6.y * INV6;
        hardswish_val.z = sum.z * relu6.z * INV6;
        hardswish_val.w = sum.w * relu6.w * INV6;
        
        float4 out_val;
        out_val.x = sum.x * hardswish_val.x;
        out_val.y = sum.y * hardswish_val.y;
        out_val.z = sum.z * hardswish_val.z;
        out_val.w = sum.w * hardswish_val.w;
        
        reinterpret_cast<float4*>(out)[i] = out_val;
    }
    
    // Handle remainder elements
    for (int64_t i = num_vectors * 4 + idx; i < num_elements; i += stride) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        float hardswish_val = val * relu6 * INV6;
        out[i] = val * hardswish_val;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto x_contig = x.contiguous();
    auto add_input_contig = add_input.contiguous();
    auto out = torch::empty_like(x_contig);
    
    int64_t num_elements = x_contig.numel();
    if (num_elements == 0) return out;
    
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    
    fused_add_and_activation_kernel<<<blocks, threads>>>(
        x_contig.data_ptr<float>(), 
        add_input_contig.data_ptr<float>(), 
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

_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = self.fused_op(x, add_input)
        return x
