import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_ops_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    const float* __restrict__ weight_bn,
    const float* __restrict__ bias_bn,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features,
    float divide_value,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    
    if (idx >= total) return;
    
    int batch = idx / out_features;
    int feat = idx % out_features;
    
    // Matrix multiplication: x[batch, :] @ W[feat, :]^T + B[feat]
    float acc = B[feat];
    #pragma unroll
    for (int i = 0; i < in_features; i++) {
        acc += x[batch * in_features + i] * W[feat * in_features + i];
    }
    
    // BatchNorm normalization
    float rmean = running_mean[feat];
    float rvar = running_var[feat];
    float invstd = rsqrtf(rvar + eps);
    float normed = (acc - rmean) * invstd;
    float bn_val = normed * weight_bn[feat] + bias_bn[feat];
    
    // Post-BN operations
    float val = bn_val + bias[0];
    val = val / divide_value;
    float sigmoid_val = 1.0f / (1.0f + expf(-val));
    out[idx] = val * sigmoid_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor x,
    torch::Tensor W,
    torch::Tensor B,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor weight_bn,
    torch::Tensor bias_bn,
    float divide_value,
    float eps
) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = W.size(0);
    auto out = torch::empty({batch_size, out_features}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size * out_features + block_size - 1) / block_size;
    
    fused_ops_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        W.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        weight_bn.data_ptr<float>(),
        bias_bn.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        divide_value,
        eps
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor W, torch::Tensor B, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor weight_bn, torch::Tensor bias_bn, float divide_value, float eps);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_ops_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bn_eps = bn_eps
        self.divide_value = divide_value
        
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias_linear = nn.Parameter(torch.randn(out_features))
        
        # BN parameters as buffers
        self.register_buffer('running_mean', torch.zeros(out_features))
        self.register_buffer('running_var', torch.ones(out_features))
        self.register_buffer('weight_bn', torch.ones(out_features))
        self.register_buffer('bias_bn', torch.zeros(out_features))
        
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.weight,
            self.bias_linear,
            self.bias,
            self.running_mean,
            self.running_var,
            self.weight_bn,
            self.bias_bn,
            self.divide_value,
            self.bn_eps
        )

batch_size = 1024
in_features = 8192
out_features = 8192
bn_eps = 1e-5
bn_momentum = 0.1
bias_shape = (1,)
divide_value = 1.0

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, bn_eps, bn_momentum, bias_shape, divide_value]