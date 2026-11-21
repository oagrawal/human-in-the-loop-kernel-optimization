import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, size_t num_elements) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    
    for (size_t i = idx; i < num_elements; i += stride) {
        float val = x[i] + add_input[i];
        // HardSwish(val) = val * relu6(val + 3) / 6
        // relu6(y) = max(0.0f, min(6.0f, y))
        float relu6 = fmaxf(0.0f, fminf(6.0f, val + 3.0f));
        float hs = val * relu6 / 6.0f;
        out[i] = val * hs;
    }
}
"""

cpp_sources = []

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul_kernel'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        
        num_elements = x.numel()
        threads = 256
        blocks = (num_elements + threads - 1) // threads
        
        fused_ops.fused_add_hardswish_mul_kernel[blocks, threads](
            x.data_ptr(), 
            add_input.data_ptr(), 
            x.data_ptr(),
            num_elements
        )
        
        return x
