import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel performing fused addition + HardSwish multiplication
cuda_sources = """
__global__ void fused_add_hardswish_kernel(const float* x_ptr, const float* add_ptr, float* out_ptr, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float y = x_ptr[i] + add_ptr[i];
        // HardSwish: hswish(y) = y * clamp(y + 3, 0, 6) / 6
        float z = y + 3.0f;
        float clamped = (z < 0.0f) ? 0.0f : ((z > 6.0f) ? 6.0f : z);
        float hswish = y * clamped / 6.0f;
        out_ptr[i] = y * hswish;
    }
}
"""

# C++ wrapper for PyTorch integration
cpp_sources = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

__global__ void fused_add_hardswish_kernel(const float* x_ptr, const float* add_ptr, float* out_ptr, int64_t n);

torch::Tensor fused_add_hardswish_forward(torch::Tensor x, torch::Tensor add_input) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(x.sizes() == add_input.sizes(), "x and add_input must have the same shape");

    int64_t num_elements = x.numel();
    auto out = torch::empty_like(x);

    if (num_elements == 0) return out;

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_add_hardswish_kernel<<<grid_size, block_size, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_hardswish_forward", &fused_add_hardswish_forward, "Fused add + HardSwish forward (CUDA)");
}
"""

# Load the custom extension (cached by PyTorch on subsequent imports)
fused_op = torch.utils.cpp_extension.load_inline(
    name='fused_add_hardswish_op',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_forward'],
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, fuses addition and HardSwish activation
    using a custom CUDA kernel to reduce memory bandwidth and kernel launch overhead.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused addition and HardSwish activation.
        """
        x = self.conv_transpose(x)
        # Ensure contiguity for direct GPU pointer access in the fused kernel
        x = x.contiguous()
        add_input = add_input.contiguous()
        # Replace separate add + hardswish with a single fused CUDA kernel
        x = fused_op.fused_add_hardswish_forward(x, add_input)
        return x
