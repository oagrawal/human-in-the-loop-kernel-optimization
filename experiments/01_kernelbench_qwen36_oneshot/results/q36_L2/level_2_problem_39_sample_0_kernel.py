import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_gemm_scale_bn_kernel(
    const float* x, const float* w, const float* b, const float* scale,
    const float* running_mean, const float* running_var,
    const float* bn_weight, const float* bn_bias,
    float* out,
    int batch_size, int in_features, int out_features, float eps) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    
    if (idx < total) {
        int i = idx / out_features;
        int j = idx % out_features;
        
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += x[i * in_features + k] * w[j * in_features + k];
        }
        sum += b[j];
        sum *= scale[j];
        
        float inv_std = rsqrtf(running_var[j] + eps);
        out[idx] = (sum - running_mean[j]) * inv_std * bn_weight[j] + bn_bias[j];
    }
}

torch::Tensor fused_gemm_scale_bn_forward(
    torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor scale,
    torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor bn_weight, torch::Tensor bn_bias,
    float eps) {
    
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = w.size(0);
    
    auto out = torch::empty_like(x);
    
    const int block_size = 256;
    const int total = batch_size * out_features;
    const int num_blocks = (total + block_size - 1) / block_size;
    
    fused_gemm_scale_bn_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), scale.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, in_features, out_features, eps);
        
    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_gemm_scale_bn_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor scale, torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor bn_weight, torch::Tensor bn_bias, float eps);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_gemm_scale_bn_forward"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)
        self.eps = eps

    def forward(self, x):
        if self.training:
            # Fallback to standard ops for training to ensure correct running stats update
            x = self.gemm(x)
            x = x * self.scale
            x = self.bn(x)
            return x
        else:
            # Use fused kernel for inference
            out = fused_ops.fused_gemm_scale_bn_forward(
                x, self.gemm.weight, self.gemm.bias, self.scale,
                self.bn.running_mean, self.bn.running_var,
                self.bn.weight, self.bn.bias, self.eps
            )
            return out