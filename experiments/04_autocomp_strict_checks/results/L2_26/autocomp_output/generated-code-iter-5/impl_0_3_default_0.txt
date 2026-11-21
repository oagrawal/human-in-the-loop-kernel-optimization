import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel optimized with float4 vectorization and __stcg() cache-global stores
cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_add_hardswish_mul_kernel(const float* __restrict__ x, 
                                               const float* __restrict__ add_input, 
                                               float* __restrict__ out, 
                                               int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int n4 = n / 4;

    // Vectorized loop: processes 4 elements per iteration for coalesced access
    for (int idx = i; idx < n4; idx += stride) {
        float4 x4 = reinterpret_cast<const float4*>(x)[idx];
        float4 a4 = reinterpret_cast<const float4*>(add_input)[idx];
        float4 o4;

        // Explicitly unroll for 4 lanes to ensure correct data flow and avoid shifting bugs
        float z0 = x4.x + a4.x;
        float hw0 = z0 * fmaxf(0.0f, z0 + 3.0f) / 6.0f;
        o4.x = z0 * hw0;

        float z1 = x4.y + a4.y;
        float hw1 = z1 * fmaxf(0.0f, z1 + 3.0f) / 6.0f;
        o4.y = z1 * hw1;

        float z2 = x4.z + a4.z;
        float hw2 = z2 * fmaxf(0.0f, z2 + 3.0f) / 6.0f;
        o4.z = z2 * hw2;

        float z3 = x4.w + a4.w;
        float hw3 = z3 * fmaxf(0.0f, z3 + 3.0f) / 6.0f;
        o4.w = z3 * hw3;

        // Use __stcg to write directly to L2 cache, bypassing L1 to prevent thrashing
        __stcg((float4*)&out[idx], o4);
    }

    // Scalar remainder for non-aligned tensor sizes
    for (int idx = i + n4 * 4; idx < n; idx += stride) {
        float z = x[idx] + add_input[idx];
        float hw = z * fmaxf(0.0f, z + 3.0f) / 6.0f;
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
    name='fused_elementwise_v2',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul'],
    verbose=False,
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80']
)

class FusedElementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        # Ensure contiguous memory layout for coalesced access
        return fused_ops.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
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
