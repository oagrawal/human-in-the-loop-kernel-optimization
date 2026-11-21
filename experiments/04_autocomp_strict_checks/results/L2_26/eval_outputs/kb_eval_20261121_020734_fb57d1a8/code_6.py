import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <math.h>

__global__ void fused_add_hardswish_mul_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int n_vec = n >> 2;

    // Vectorized loop: each thread processes stride chunks of 4 elements
    for (int idx = i; idx < n_vec; idx += stride) {
        float4 x_v = reinterpret_cast<const float4*>(x)[idx];
        float4 add_v = reinterpret_cast<const float4*>(add_input)[idx];
        float4 out_v;

        // Process each component independently to avoid branches and enable parallel scheduling
        float z0 = x_v.x + add_v.x;
        float hw0 = z0 * fmaxf(0.0f, z0 + 3.0f) * 0.16666667f;
        out_v.x = z0 * hw0;

        float z1 = x_v.y + add_v.y;
        float hw1 = z1 * fmaxf(0.0f, z1 + 3.0f) * 0.16666667f;
        out_v.y = z1 * hw1;

        float z2 = x_v.z + add_v.z;
        float hw2 = z2 * fmaxf(0.0f, z2 + 3.0f) * 0.16666667f;
        out_v.z = z2 * hw2;

        float z3 = x_v.w + add_v.w;
        float hw3 = z3 * fmaxf(0.0f, z3 + 3.0f) * 0.16666667f;
        out_v.w = z3 * hw3;

        reinterpret_cast<float4*>(out)[idx] = out_v;
    }

    // Tail loop for remaining elements (when n is not a multiple of 4)
    int tail_start = n_vec * stride;
    for (int idx = tail_start + i; idx < n; idx += stride) {
        float z = x[idx] + add_input[idx];
        float hw = z * fmaxf(0.0f, z + 3.0f) * 0.16666667f;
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

# Compile the fused extension inline
fused_ops = torch.utils.cpp_extension.load_inline(
    name='fused_elementwise',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul'],
    verbose=False,
    extra_cuda_cflags=['-O3', '-arch=sm_80']
)

class FusedElementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        # Ensure contiguous memory layout for coalesced vectorized access
        return fused_ops.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        # Simplified backward for compatibility as in original
        return grad_output, grad_output

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized by fusing the addition and activation into a single CUDA kernel to minimize global memory accesses.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D', H', W').
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D', H', W') after fused addition and HardSwish activation.
        """
        x = self.conv_transpose(x)
        # Replace separate add + activation with a single fused kernel launch
        x = FusedElementwise.apply(x, add_input)
        return x
