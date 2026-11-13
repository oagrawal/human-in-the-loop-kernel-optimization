import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

reverse_cumsum_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void reverse_cumsum_kernel(const float* x, float* out, int64_t N, int64_t M) {
    int64_t row = blockIdx.x;
    if (row < N) {
        float sum = 0.0f;
        const float* x_row = x + row * M;
        float* out_row = out + row * M;
        for (int64_t j = M - 1; j >= 0; --j) {
            sum += x_row[j];
            out_row[j] = sum;
        }
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor x, int64_t dim) {
    TORCH_CHECK(x.device().is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be FP32");
    
    x = x.contiguous();
    
    int64_t dim_size = x.size(dim);
    int64_t num_elements = x.numel();
    int64_t N = num_elements / dim_size;
    
    auto out = torch::zeros_like(x);
    
    const int block_size = 1;
    const int num_blocks = N;
    
    reverse_cumsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, dim_size);
    
    return out;
}
"""

reverse_cumsum_cpp_source = "torch::Tensor reverse_cumsum_cuda(torch::Tensor x, int64_t dim);"

reverse_cumsum = load_inline(
    name="reverse_cumsum",
    cpp_sources=reverse_cumsum_cpp_source,
    cuda_sources=reverse_cumsum_source,
    functions=["reverse_cumsum_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O3"],
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.reverse_cumsum = reverse_cumsum

    def forward(self, x):
        return self.reverse_cumsum.reverse_cumsum_cuda(x, self.dim)