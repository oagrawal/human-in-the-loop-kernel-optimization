import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void argmin_kernel(const float* __restrict__ x, int64_t* __restrict__ out,
                              int N, int H, int W, int stride_h, int stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * W;
    if (idx >= total) return;

    int n = idx / W;
    int w = idx % W;

    const float* ptr = x + n * stride_h + w;
    float min_val = ptr[0];
    int64_t min_idx = 0;

    #pragma unroll
    for (int h = 1; h < H; ++h) {
        float val = ptr[h * stride_h];
        if (val < min_val) {
            min_val = val;
            min_idx = h;
        }
    }
    out[idx] = min_idx;
}

torch::Tensor argmin_cuda(torch::Tensor x, int64_t dim) {
    TORCH_CHECK(x.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(x.dim() == 3, "Input must be a 3D tensor");
    TORCH_CHECK(dim == 1, "Optimized kernel supports only dim=1");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    auto N = x.size(0);
    auto H = x.size(1);
    auto W = x.size(2);
    
    auto out = torch::empty({N, W}, x.options().dtype(torch::kInt64));
    
    const int block_size = 256;
    const int total_elements = N * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    argmin_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<int64_t>(),
        N, H, W,
        static_cast<int>(x.stride(1)),
        static_cast<int>(x.stride(2))
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
    
    return out;
}
"""

cpp_source = "torch::Tensor argmin_cuda(torch::Tensor x, int64_t dim);"

argmin_op = load_inline(
    name="argmin_op",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["argmin_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-std=c++17"]
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_op.argmin_cuda(x, self.dim)