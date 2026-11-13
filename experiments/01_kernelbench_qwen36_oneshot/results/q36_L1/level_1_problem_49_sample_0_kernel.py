import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

max_reduce_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void max_reduce_kernel(const float* input, float* output, int reduce_size, int reduce_stride, int output_numel) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < output_numel) {
        float max_val = -FLT_MAX;
        int base = t * reduce_size;
        for (int k = 0; k < reduce_size; ++k) {
            int idx = base + k * reduce_stride;
            float val = input[idx];
            if (val > max_val) max_val = val;
        }
        output[t] = max_val;
    }
}

torch::Tensor max_reduce_cuda(torch::Tensor x, int dim) {
    if (dim < 0) dim += x.dim();
    int reduce_size = x.size(dim);
    int reduce_stride = x.stride(dim);
    int output_numel = x.numel() / reduce_size;
    
    std::vector<int64_t> output_shape = x.sizes().vec();
    output_shape.erase(output_shape.begin() + dim);
    auto output = torch::empty(output_shape, x.options());
    
    const int block_size = 256;
    const int num_blocks = (output_numel + block_size - 1) / block_size;
    
    max_reduce_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), output.data_ptr<float>(), reduce_size, reduce_stride, output_numel);
    
    return output;
}
"""

max_reduce_cpp_source = (
    "torch::Tensor max_reduce_cuda(torch::Tensor x, int dim);"
)

max_reduce = load_inline(
    name="max_reduce",
    cpp_sources=max_reduce_cpp_source,
    cuda_sources=max_reduce_source,
    functions=["max_reduce_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.max_reduce = max_reduce

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_reduce.max_reduce_cuda(x, self.dim)