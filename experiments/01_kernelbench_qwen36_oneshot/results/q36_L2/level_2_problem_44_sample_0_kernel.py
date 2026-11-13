import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_scale_pool_kernel(const float* x, float multiplier, float* out, int batch, int channels, int height, int width) {
    int b = blockIdx.x / channels;
    int c = blockIdx.x % channels;
    
    int spatial_size = height * width;
    float sum = 0.0f;
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    for (int i = tid; i < spatial_size; i += stride) {
        int idx = ((b * channels + c) * spatial_size + i);
        sum += x[idx];
    }
    
    __shared__ float sdata[256];
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        out[b * channels + c] = sum * multiplier / spatial_size;
    }
}

torch::Tensor fused_scale_pool_cuda(torch::Tensor x, float multiplier) {
    auto batch = x.size(0);
    auto channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);
    
    auto out = torch::empty({batch, channels, 1, 1}, x.options());
    
    const int block_size = 256;
    const int num_blocks = batch * channels;
    
    fused_scale_pool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), multiplier, out.data_ptr<float>(), batch, channels, height, width);
    
    return out;
}
"""

cpp_source = """
torch::Tensor fused_scale_pool_cuda(torch::Tensor x, float multiplier);
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_scale_pool_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O2"],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        x = self.fused_ops.fused_scale_pool_cuda(x, self.multiplier)
        return x