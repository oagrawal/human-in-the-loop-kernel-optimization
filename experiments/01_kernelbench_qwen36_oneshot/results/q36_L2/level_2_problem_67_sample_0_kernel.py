import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_gelu_pool_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_gelu_pool_kernel(const float* x, float* out, int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = batch_size * channels;
    if (idx < total_pairs) {
        int b = idx / channels;
        int c = idx % channels;
        
        float sum = 0.0f;
        int hw = height * width;
        int offset = b * channels * height * width + c * height * width;
        
        for (int i = 0; i < hw; ++i) {
            float val = x[offset + i];
            float gelu_val = 0.5f * val * (1.0f + tanhf(sqrtf(2.0f / 3.14159265358979323846f) * (val + 0.044715f * val * val * val)));
            sum += gelu_val;
        }
        out[idx] = sum / hw;
    }
}

torch::Tensor fused_gelu_pool_cuda(torch::Tensor x) {
    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);
    
    auto out = torch::empty({batch_size, channels}, x.options());
    
    const int block_size = 256;
    int total_pairs = batch_size * channels;
    int num_blocks = (total_pairs + block_size - 1) / block_size;
    
    fused_gelu_pool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, channels, height, width);
    
    return out;
}
"""

fused_gelu_pool_cpp_source = (
    "torch::Tensor fused_gelu_pool_cuda(torch::Tensor x);"
)

fused_gelu_pool = load_inline(
    name="fused_gelu_pool",
    cpp_sources=fused_gelu_pool_cpp_source,
    cuda_sources=fused_gelu_pool_source,
    functions=["fused_gelu_pool_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused_op = fused_gelu_pool

    def forward(self, x):
        x = self.conv(x)
        x = self.fused_op.fused_gelu_pool_cuda(x)
        return x