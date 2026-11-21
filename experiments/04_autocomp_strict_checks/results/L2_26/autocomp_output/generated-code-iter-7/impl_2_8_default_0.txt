import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int n) {
    __shared__ float sh_x[256];
    __shared__ float sh_add[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    
    if (idx < n) {
        sh_x[tid] = x[idx];
        sh_add[tid] = add_input[idx];
    }
    __syncthreads();
    
    if (idx < n) {
        float z = sh_x[tid] + sh_add[tid];
        float hw = z * fmaxf(0.0f, z + 3.0f) * 0.16666666666666666f;
        out[idx] = z * hw;
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n == 0) return out;

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    fused_add_hardswish_mul_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), n
    );
    return out;
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input);
"""

fused_ops = torch.utils.cpp_extension.load_inline(
    name='fused_elementwise',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul'],
    verbose=False,
    extra_cuda_cflags=['-O3', '-arch=sm_80', '--use_fast_math']
)

class FusedElementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        return fused_ops.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, grad_output

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = FusedElementwise.apply(x, add_input)
        return x
