import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void custom_hsw_mul_kernel(const float *x, float *out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        float val = x[i];
        // HardSwish(x) = x * min(max(x+3, 0), 6) / 6
        // We compute out[i] = val * HardSwish(val) in a single pass
        float hsw = val * fmaxf(0.0f, fminf(val + 3.0f, 6.0f)) / 6.0f;
        out[i] = val * hsw;
    }
}

torch::Tensor custom_hsw_mul(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) return out;
    
    int threads = 512;
    int blocks = (n + threads - 1) / threads;
    
    custom_hsw_mul_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n
    );
    return out;
}
"""

cpp_source = ""

def load_custom_op():
    return torch.utils.cpp_extension.load_inline(
        name="custom_hsw_mul_ext",
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        functions=["custom_hsw_mul"],
        is_python_module=False,
        with_cuda=True,
        extra_cuda_cflags=["-O3"],
    )

# Load the custom CUDA extension at import time
_custom_op = load_custom_op()
custom_hsw_mul = _custom_op.custom_hsw_mul

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = x + add_input
        # Replace PyTorch operation with fused CUDA kernel
        x = custom_hsw_mul(x)
        return x
