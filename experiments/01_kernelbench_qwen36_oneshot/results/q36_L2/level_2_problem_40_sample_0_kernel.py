import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_gemm_scale_add_kernel(
    const float* x, const float* W, const float* b, 
    float* out, int batch_size, int in_features, int out_features, float new_scaling_factor) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    
    if (idx < total_elements) {
        int i = idx / out_features;
        int j = idx % out_features;
        
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += x[i * in_features + k] * W[j * in_features + k];
        }
        sum += b[j];
        sum *= new_scaling_factor;
        out[idx] = sum;
    }
}

torch::Tensor fused_gemm_scale_add_cuda(torch::Tensor x, torch::Tensor W, torch::Tensor b, float scaling_factor) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = W.size(0);
    
    auto out = torch::empty({batch_size, out_features}, x.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_features;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    float new_scaling_factor = 1.0f + scaling_factor;
    
    fused_gemm_scale_add_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), W.data_ptr<float>(), b.data_ptr<float>(), 
        out.data_ptr<float>(), batch_size, in_features, out_features, new_scaling_factor);
        
    return out;
}
"""

cpp_source = "torch::Tensor fused_gemm_scale_add_cuda(torch::Tensor x, torch::Tensor W, torch::Tensor b, float scaling_factor);"

fused_gemm = load_inline(
    name="fused_gemm",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_gemm_scale_add_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor
        self.W = nn.Parameter(torch.randn(out_features, in_features))
        self.b = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        x = x.contiguous()
        W = self.W.contiguous()
        b = self.b.contiguous()
        return fused_gemm.fused_gemm_scale_add_cuda(x, W, b, self.scaling_factor)