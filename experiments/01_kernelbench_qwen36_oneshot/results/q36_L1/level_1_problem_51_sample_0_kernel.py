import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

argmax_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void argmax_kernel(const float* x, int64_t* out, int batch_size, int dim1, int dim2) {
    int idx = blockIdx.x;
    int batch = idx / dim2;
    int col = idx % dim2;
    
    const float* row = x + batch * dim1 * dim2 + col;
    int stride = dim2;
    
    extern __shared__ char s_data[];
    float* s_vals = reinterpret_cast<float*>(s_data);
    int32_t* s_idxs = reinterpret_cast<int32_t*>(s_data + dim1 * sizeof(float));
    
    int tid = threadIdx.x;
    int total_threads = blockDim.x;
    
    for (int i = tid; i < dim1; i += total_threads) {
        s_vals[i] = row[i * stride];
        s_idxs[i] = i;
    }
    __syncthreads();
    
    for (int s = total_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_vals[tid + s] > s_vals[tid]) {
                s_vals[tid] = s_vals[tid + s];
                s_idxs[tid] = s_idxs[tid + s];
            }
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        out[idx] = s_idxs[0];
    }
}

torch::Tensor argmax_cuda(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(x.dim() == 3, "Input must be 3D tensor");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported in this optimized kernel");
    
    int batch_size = x.size(0);
    int dim1 = x.size(1);
    int dim2 = x.size(2);
    
    auto out = torch::empty({batch_size, dim2}, torch::kInt64, x.device());
    
    int blocks = batch_size * dim2;
    int threads = 256;
    size_t shared_mem_size = dim1 * (sizeof(float) + sizeof(int32_t));
    
    argmax_kernel<<<blocks, threads, shared_mem_size>>>(x.data_ptr<float>(), out.data_ptr<int64_t>(), batch_size, dim1, dim2);
    
    return out;
}
"""

argmax_cpp_source = "torch::Tensor argmax_cuda(torch::Tensor x, int dim);"

argmax_module = load_inline(
    name="argmax_cuda_impl",
    cpp_sources=argmax_cpp_source,
    cuda_sources=argmax_cuda_source,
    functions=["argmax_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax_module.argmax_cuda(x, self.dim)