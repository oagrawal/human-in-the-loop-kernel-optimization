import torch
import torch.nn as nn
from torch.utils import cpp_extension

cuda_sources = r"""
__global__ void fused_add_hardswish_kernel(const float* conv_out, const float* add_input, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        float val = conv_out[i] + add_input[i];
        float relu6_x3 = val + 3.0f;
        float clipped = fminf(fmaxf(relu6_x3, 0.0f), 6.0f);
        float hardswish_val = val * clipped / 6.0f;
        out[i] = val * hardswish_val;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_add_hardswish(torch::Tensor conv_out, torch::Tensor add_input) {
    TORCH_CHECK(conv_out.is_cuda(), "conv_out must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(conv_out.is_contiguous(), "conv_out must be contiguous");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous");
    TORCH_CHECK(conv_out.scalar_type() == torch::kFloat32, "Only float32 supported");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "Only float32 supported");

    auto out = torch::empty_like(conv_out);
    int N = conv_out.numel();
    int block = 256;
    int grid = (N + block - 1) / block;
    
    fused_add_hardswish_kernel<<<grid, block, 0, conv_out.stream()>>>(
        conv_out.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), N
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_hardswish", &fused_add_hardswish, "Fused add and HardSwish multiplication");
}
"""

custom_ops = cpp_extension.load_inline(
    name="fused_add_hardswish_op",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O2"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = custom_ops.fused_add_hardswish(x, add_input)
        return x
