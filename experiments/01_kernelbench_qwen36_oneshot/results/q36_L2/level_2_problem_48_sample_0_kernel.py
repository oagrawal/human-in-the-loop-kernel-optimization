import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_postprocess_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_postprocess_kernel(const float* x, const float* scaling, const float* bias, float* out, int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * D * H * W;
    if (idx < total_elements) {
        int stride_spatial = D * H * W;
        int c = idx / stride_spatial;
        
        float val = x[idx];
        float s = scaling[c];
        float b = bias[c];
        
        float scaled = s * val;
        float tanhed = tanhf(scaled);
        float biased = b * tanhed;
        float sigm = 1.0f / (1.0f + expf(-biased));
        
        out[idx] = sigm;
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor x, torch::Tensor scaling, torch::Tensor bias) {
    AT_ASSERTM(x.is_contiguous(), "x must be contiguous");
    AT_ASSERTM(scaling.is_contiguous(), "scaling must be contiguous");
    AT_ASSERTM(bias.is_contiguous(), "bias must be contiguous");
    
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    
    auto out = torch::empty_like(x);
    
    int total_elements = B * C * D * H * W;
    if (total_elements == 0) return out;
    
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_postprocess_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), 
        scaling.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        out.data_ptr<float>(), 
        B, C, D, H, W
    );
    
    return out;
}
"""

fused_postprocess_cpp_source = (
    "torch::Tensor fused_postprocess_cuda(torch::Tensor x, torch::Tensor scaling, torch::Tensor bias);"
)

fused_postprocess = load_inline(
    name="fused_postprocess",
    cpp_sources=fused_postprocess_cpp_source,
    cuda_sources=fused_postprocess_source,
    functions=["fused_postprocess_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_postprocess = fused_postprocess

    def forward(self, x):
        x = self.conv(x)
        x = self.fused_postprocess.fused_postprocess_cuda(x, self.scaling_factor, self.bias)
        return x