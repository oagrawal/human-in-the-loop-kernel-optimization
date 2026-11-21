import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>

__global__ void fused_add_and_activation_kernel(const float* __restrict__ x,
                                                const float* __restrict__ add_input,
                                                float* __restrict__ out,
                                                int64_t num_elements) {
    // Grid-stride loop ensures safe execution for any tensor size while maintaining coalescing
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t vec_len = num_elements / 4;

    // Vectorized load/store using float4 for coalesced global memory access
    for (int64_t i = idx; i < vec_len; i += blockDim.x * gridDim.x) {
        float4 x_v = reinterpret_cast<const float4*>(x)[i];
        float4 add_v = reinterpret_cast<const float4*>(add_input)[i];
        float4 out_v;

        // Process 4 elements in parallel using vectorized components
        float val0 = x_v.x + add_v.x;
        float relu0 = fmaxf(0.0f, fminf(val0 + 3.0f, 6.0f));
        out_v.x = val0 * (val0 * relu0 / 6.0f);

        float val1 = x_v.y + add_v.y;
        float relu1 = fmaxf(0.0f, fminf(val1 + 3.0f, 6.0f));
        out_v.y = val1 * (val1 * relu1 / 6.0f);

        float val2 = x_v.z + add_v.z;
        float relu2 = fmaxf(0.0f, fminf(val2 + 3.0f, 6.0f));
        out_v.z = val2 * (val2 * relu2 / 6.0f);

        float val3 = x_v.w + add_v.w;
        float relu3 = fmaxf(0.0f, fminf(val3 + 3.0f, 6.0f));
        out_v.w = val3 * (val3 * relu3 / 6.0f);

        reinterpret_cast<float4*>(out)[i] = out_v;
    }

    // Handle remaining elements not divisible by 4 with minimal divergence
    for (int64_t i = vec_len * 4 + idx; i < num_elements; i += blockDim.x * gridDim.x) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out[i] = val * (val * relu6 / 6.0f);
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    // Ensure contiguous layout for guaranteed coalesced vectorized access
    x = x.contiguous();
    add_input = add_input.contiguous();

    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();

    int threads = 256; // Optimal block size for A100
    int blocks = (num_elements + threads - 1) / threads;
    if (num_elements == 0) blocks = 1;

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

# Compile the fused kernel once at module level
_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3'],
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
