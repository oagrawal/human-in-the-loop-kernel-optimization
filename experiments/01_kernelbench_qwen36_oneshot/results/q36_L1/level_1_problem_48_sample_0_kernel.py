import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

mean_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void mean_kernel(const float* x, float* out, int B, int D1, int D2, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int total_out = 1;
    int red_size = 1;
    int red_stride = 1;
    
    if (dim == 0) {
        total_out = D1 * D2;
        red_size = B;
        red_stride = D1 * D2;
    } else if (dim == 1) {
        total_out = B * D2;
        red_size = D1;
        red_stride = D2;
    } else {
        total_out = B * D1;
        red_size = D2;
        red_stride = 1;
    }
    
    if (idx < total_out) {
        float sum = 0.0f;
        int b = 0, d1 = 0, d2 = 0;
        if (dim == 0) {
            d2 = idx % D2;
            d1 = (idx / D2) % D1;
        } else if (dim == 1) {
            b = idx / D2;
            d2 = idx % D2;
        } else {
            b = idx / D1;
            d1 = idx % D1;
        }
        
        int base_idx = b * D1 * D2 + d1 * D2 + d2;
        for (int i = 0; i < red_size; i++) {
            sum += x[base_idx + i * red_stride];
        }
        out[idx] = sum / red_size;
    }
}

torch::Tensor mean_cuda(torch::Tensor x, int dim) {
    int B = x.size(0);
    int D1 = x.size(1);
    int D2 = x.size(2);
    
    torch::Tensor out;
    if (dim == 0) {
        out = torch::empty({D1, D2}, x.options());
    } else if (dim == 1) {
        out = torch::empty({B, D2}, x.options());
    } else {
        out = torch::empty({B, D1}, x.options());
    }
    
    int total_out = out.numel();
    int block_size = 256;
    int num_blocks = (total_out + block_size - 1) / block_size;
    
    mean_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), B, D1, D2, dim);
    
    return out;
}
"""

mean_cpp_source = "torch::Tensor mean_cuda(torch::Tensor x, int dim);"

mean_op = load_inline(
    name="mean_cuda",
    cpp_sources=mean_cpp_source,
    cuda_sources=mean_source,
    functions=["mean_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mean_func = mean_op.mean_cuda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean_func(x, self.dim)