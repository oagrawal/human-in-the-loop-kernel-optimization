import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <tuple>

__global__ void fused_add_hardswish_forward_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx] + add_input[idx];
        // hardswish(val) = val * relu6(val + 3) / 6
        float relu6 = fminf(6.0f, fmaxf(0.0f, val + 3.0f));
        float hs = val * relu6 * (1.0f / 6.0f);
        out[idx] = val * hs;
    }
}

__global__ void fused_add_hardswish_backward_kernel(const float* __restrict__ x, const float* __restrict__ add_input, const float* __restrict__ grad_output, float* __restrict__ grad_x, float* __restrict__ grad_add, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx] + add_input[idx];
        float relu6 = fminf(6.0f, fmaxf(0.0f, val + 3.0f));
        float r = relu6 * (1.0f / 6.0f);
        // Gradient of relu6/6 is 1/6 when -3 <= val <= 3, else 0
        float dr = (val >= -3.0f && val <= 3.0f) ? (1.0f / 6.0f) : 0.0f;
        
        // f(val) = val^2 * r(val)
        // f'(val) = 2*val*r(val) + val^2*dr(val)
        float grad_val = 2.0f * val * r + val * val * dr;
        float grad = grad_output[idx] * grad_val;
        
        grad_x[idx] = grad;
        grad_add[idx] = grad;
    }
}

torch::Tensor fused_add_hardswish_forward(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int N = x.numel();
    if (N == 0) return out;
    int block = 256;
    int grid = (N + block - 1) / block;
    fused_add_hardswish_forward_kernel<<<grid, block>>>(x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_hardswish_backward(torch::Tensor x, torch::Tensor add_input, torch::Tensor grad_output) {
    auto grad_x = torch::empty_like(x);
    auto grad_add = torch::empty_like(add_input);
    int N = x.numel();
    if (N == 0) return {grad_x, grad_add};
    int block = 256;
    int grid = (N + block - 1) / block;
    fused_add_hardswish_backward_kernel<<<grid, block>>>(x.data_ptr<float>(), add_input.data_ptr<float>(), grad_output.data_ptr<float>(), grad_x.data_ptr<float>(), grad_add.data_ptr<float>(), N);
    return {grad_x, grad_add};
}
"""

cpp_source = ""

class FusedAddHardswishFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        ctx.save_for_backward(x, add_input)
        return fused_add_hardswish_forward(x, add_input)

    @staticmethod
    def backward(ctx, grad_output):
        x, add_input = ctx.saved_tensors
        grad_x, grad_add = fused_add_hardswish_backward(x, add_input, grad_output)
        return grad_x, grad_add

# Compile and register the fused kernels
_module = load_inline(
    name='fused_add_hardswish_v4',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_forward', 'fused_add_hardswish_backward'],
    extra_cuda_cflags=['--use_fast_math', '-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew with fused addition and activation kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        # Fused kernel replaces separate addition + activation steps
        x = FusedAddHardswishFunc.apply(x, add_input)
        return x
