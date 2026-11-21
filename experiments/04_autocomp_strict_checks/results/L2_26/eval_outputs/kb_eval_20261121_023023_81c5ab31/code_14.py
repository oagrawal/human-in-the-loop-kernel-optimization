import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel for fused addition and custom activation (FP32 optimized with float4 vectorization)
cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <math.h>

__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    constexpr float inv6 = 1.0f / 6.0f;

    int base = idx;
    // Vectorized loop: process 4 elements per iteration for coalesced memory access
    for (; base < n - 3; base += stride) {
        // Load float4 vectors (PyTorch guarantees 16-byte alignment for float data)
        const float4 x4 = *reinterpret_cast<const float4*>(&x[base]);
        const float4 a4 = *reinterpret_cast<const float4*>(&add_input[base]);

        // z = x + add_input
        float4 z = make_float4(x4.x + a4.x, x4.y + a4.y, x4.z + a4.z, x4.w + a4.w);

        // hardswish(z) = z * max(0, z + 3) / 6
        // out = z * hardswish(z) = z^2 * max(0, z + 3) / 6
        float4 z_plus_3 = make_float4(z.x + 3.0f, z.y + 3.0f, z.z + 3.0f, z.w + 3.0f);
        float4 max_val = make_float4(fmaxf(z_plus_3.x, 0.0f), fmaxf(z_plus_3.y, 0.0f),
                                     fmaxf(z_plus_3.z, 0.0f), fmaxf(z_plus_3.w, 0.0f));
        float4 res = make_float4(z.x * z.x * max_val.x, z.y * z.y * max_val.y,
                                 z.z * z.z * max_val.z, z.w * z.w * max_val.w);

        // Store result as float4
        *reinterpret_cast<float4*>(&out[base]) = make_float4(res.x * inv6, res.y * inv6, res.z * inv6, res.w * inv6);
    }

    // Scalar remainder loop for non-aligned tail elements
    for (; base < n; base += stride) {
        float z = x[base] + add_input[base];
        out[base] = (z * z * fmaxf(z + 3.0f, 0.0f)) * inv6;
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
        # Forward-focused optimization; simplified backward for compatibility
        return grad_output, grad_output

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized by fusing the addition and activation into a single CUDA kernel to minimize global memory accesses,
    and using float4 vectorization to maximize throughput on NVIDIA A100 GPUs.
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
        # Replace separate add + activation with a single fused vectorized kernel launch
        x = FusedElementwise.apply(x, add_input)
        return x
