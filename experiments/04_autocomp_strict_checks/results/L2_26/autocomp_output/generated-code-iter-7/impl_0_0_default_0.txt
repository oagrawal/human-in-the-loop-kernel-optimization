import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Enable TF32 and cudnn benchmark for optimal A100 performance
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True

cuda_source = """
#include <torch/extension.h>

constexpr float INV6 = 0.16666666666666666f;

__global__ void fused_add_and_activation_kernel(const float* x, const float* add_input, float* out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = x[idx] + add_input[idx];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        float hardswish_val = val * relu6 * INV6;
        out[idx] = val * hardswish_val;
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
