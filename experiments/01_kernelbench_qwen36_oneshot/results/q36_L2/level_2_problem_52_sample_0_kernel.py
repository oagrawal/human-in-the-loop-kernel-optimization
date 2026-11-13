import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_act_bn_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    int batch_size,
    int channels,
    int spatial_size,
    float eps) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * spatial_size;
    
    if (idx < total_elements) {
        float val = x[idx];
        
        // Numerically stable softplus: log(1 + exp(x))
        float sp;
        if (val > 20.0f) {
            sp = val;
        } else if (val < -20.0f) {
            sp = expf(val);
        } else {
            sp = logf(1.0f + expf(val));
        }
        
        float tanh_sp = tanhf(sp);
        float activated = val * tanh_sp;
        
        // BatchNorm inference: (x - mean) / sqrt(var + eps) * weight + bias
        int c = idx / spatial_size;
        float mean = running_mean[c];
        float var = running_var[c];
        float w = weight[c];
        float b = bias[c];
        
        float inv_std = rsqrtf(var + eps);
        out[idx] = (activated - mean) * inv_std * w + b;
    }
}

torch::Tensor fused_act_bn_cuda(
    torch::Tensor x, 
    torch::Tensor weight, 
    torch::Tensor bias, 
    torch::Tensor running_mean, 
    torch::Tensor running_var, 
    float eps) 
{
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int channels = x.size(1);
    int spatial_size = x.numel() / (batch_size * channels);
    
    int total_elements = batch_size * channels * spatial_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_act_bn_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        batch_size,
        channels,
        spatial_size,
        eps
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor fused_act_bn_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);"

fused_op = load_inline(
    name="fused_act_bn",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_act_bn_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)
        self.eps = eps

    def forward(self, x):
        x = self.conv(x)
        # Fuse activation and BatchNorm into a single custom CUDA kernel
        x = fused_op.fused_act_bn_cuda(
            x, 
            self.bn.weight, 
            self.bn.bias, 
            self.bn.running_mean, 
            self.bn.running_var, 
            self.eps
        )
        return x