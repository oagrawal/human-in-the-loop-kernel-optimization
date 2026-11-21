import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>

// Precompute reciprocal to substitute division with multiplication
constexpr float INV6 = 0.16666666666666666f;

__global__ void fused_add_and_activation_kernel(const float* x, const float* add_input, float* out, int64_t num_elements) {
    // Start index scaled by 4 for float4 vectorization
    int64_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int64_t grid_stride = gridDim.x * blockDim.x * 4;

    int64_t i = idx;
    // Vectorized loop: processes 4 elements per iteration for coalesced 128-bit memory transactions
    for (; i < num_elements - 3; i += grid_stride) {
        // Load 4 floats at once (coalesced 128-bit access)
        float4 v1 = *reinterpret_cast<const float4*>(&x[i]);
        float4 v2 = *reinterpret_cast<const float4*>(&add_input[i]);

        float4 res;
        // Compute fused operation: val * hardswish(val) = val^2 * relu6(val+3) / 6
        // With --use_fast_math, fmaxf/fminf are replaced by faster hardware instructions
        float s1 = v1.x + v2.x; res.x = s1 * s1 * fmaxf(0.0f, fminf(s1 + 3.0f, 6.0f)) * INV6;
        float s2 = v1.y + v2.y; res.y = s2 * s2 * fmaxf(0.0f, fminf(s2 + 3.0f, 6.0f)) * INV6;
        float s3 = v1.z + v2.z; res.z = s3 * s3 * fmaxf(0.0f, fminf(s3 + 3.0f, 6.0f)) * INV6;
        float s4 = v1.w + v2.w; res.w = s4 * s4 * fmaxf(0.0f, fminf(s4 + 3.0f, 6.0f)) * INV6;

        // Store 4 floats at once (coalesced 128-bit access)
        *reinterpret_cast<float4*>(&out[i]) = res;
    }

    // Scalar remainder loop for non-multiple-of-4 elements
    for (; i < num_elements; ++i) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out[i] = val * val * relu6 * INV6;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    int threads = 256;
    
    // Calculate grid size based on float4 chunks to match vectorized kernel
    int64_t num_chunks = (num_elements + 3) / 4;
    int blocks = (num_chunks + threads - 1) / threads;
    
    // Ensure enough blocks for large tensors, cap at reasonable limit to avoid launch overhead
    blocks = min(blocks, 65535);
    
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

# Compile the fused kernel once at module level with --use_fast_math for higher throughput
_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    functions=["fused_add_and_activation"],
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a 3D transposed convolution, fuses the addition 
    and custom HardSwish multiplication into a single CUDA kernel to reduce global 
    memory passes and kernel launch overhead.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Kept for semantic equivalence with original signature
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # Bind the fused CUDA operation
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused addition and custom activation.
        """
        x = self.conv_transpose(x)
        # Single-pass fused kernel replaces separate add and activation operations
        x = self.fused_op(x, add_input)
        return x
