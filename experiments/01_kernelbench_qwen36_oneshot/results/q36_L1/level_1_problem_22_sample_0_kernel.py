import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for Tanh activation
tanh_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void tanh_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < size; i += stride) {
        out[i] = tanhf(in[i]);
    }
}

torch::Tensor tanh_cuda(torch::Tensor in) {
    TORCH_CHECK(in.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(in.scalar_type() == torch::kFloat32, "Input must be FP32");
    TORCH_CHECK(in.is_contiguous(), "Input must be contiguous");
    
    auto out = torch::empty_like(in);
    const int block_size = 256;
    const int num_elements = in.numel();
    const int num_blocks = (num_elements + block_size - 1) / block_size;
    
    tanh_kernel<<<num_blocks, block_size>>>(in.data_ptr<float>(), out.data_ptr<float>(), num_elements);
    
    return out;
}
"""

tanh_cpp_source = "torch::Tensor tanh_cuda(torch::Tensor in);"

# Compile the inline CUDA code for Tanh
tanh_op = load_inline(
    name="tanh_op",
    cpp_sources=tanh_cpp_source,
    cuda_sources=tanh_source,
    functions=["tanh_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Tanh activation using a custom CUDA operator.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Tanh activation to the input tensor using custom CUDA kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Tanh applied, same shape as input.
        """
        return tanh_op.tanh_cuda(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim).cuda()
    return [x]

def get_init_inputs():
    return []