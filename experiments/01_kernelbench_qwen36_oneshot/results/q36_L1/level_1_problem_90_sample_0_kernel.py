import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void cumprod_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int seq_len) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_x = x + row * seq_len;
    float* row_out = out + row * seq_len;

    int tid = threadIdx.x;
    int n = blockDim.x;
    int elements_per_thread = (seq_len + n - 1) / n;
    
    extern __shared__ float s_scan[];
    
    float local_last = 1.0f;
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < seq_len) {
            local_last *= row_x[idx];
        }
    }
    s_scan[tid] = local_last;
    __syncthreads();
    
    for (int i = 1; i < n; ++i) {
        s_scan[i] = s_scan[i - 1] * s_scan[i];
    }
    __syncthreads();
    
    float block_prefix = (tid > 0) ? s_scan[tid - 1] : 1.0f;
    float current_prod = block_prefix;
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < seq_len) {
            current_prod *= row_x[idx];
            row_out[idx] = current_prod;
        }
    }
}

torch::Tensor cumprod_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be FP32");
    
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int seq_len = x.size(1);
    
    if (batch_size == 0 || seq_len == 0) return out;
    
    const int block_size = 256;
    const int num_blocks = batch_size;
    
    cumprod_kernel<<<num_blocks, block_size, block_size * sizeof(float)>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, seq_len
    );
    
    return out;
}
"""

cumprod_cpp_source = (
    "torch::Tensor cumprod_cuda(torch::Tensor x);"
)

cumprod = load_inline(
    name="cumprod_cuda",
    cpp_sources=cumprod_cpp_source,
    cuda_sources=cuda_source,
    functions=["cumprod_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim != 1:
            # Transpose to move target dimension to the last position for optimal kernel execution
            x = x.transpose(self.dim, -1).contiguous()
            out = cumprod.cumprod_cuda(x)
            out = out.transpose(-1, self.dim)
            return out
        return cumprod.cumprod_cuda(x)