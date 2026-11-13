import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

batch_norm2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void batch_norm2d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    float* __restrict__ out,
    int N, int C, int HW, float eps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * HW;

    for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
        int c_idx = (i / HW) % C;
        float mean = running_mean[c_idx];
        float var = running_var[c_idx];
        float inv_std = rsqrtf(var + eps);
        float gamma = weight[c_idx];
        float beta = bias[c_idx];

        out[i] = (x[i] - mean) * inv_std * gamma + beta;
    }
}

torch::Tensor batch_norm2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto out = torch::empty_like(x);
    float eps = 1e-5;
    int HW = H * W;

    const int block_size = 256;
    int total_elements = N * C * HW;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    batch_norm2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(), out.data_ptr<float>(), N, C, HW, eps);

    return out;
}
"""

batch_norm2d_cpp_source = (
    "torch::Tensor batch_norm2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var);"
)

batch_norm2d = load_inline(
    name="batch_norm2d",
    cpp_sources=batch_norm2d_cpp_source,
    cuda_sources=batch_norm2d_source,
    functions=["batch_norm2d_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batch_norm2d.batch_norm2d_cuda(
            x, 
            self.bn.weight, 
            self.bn.bias, 
            self.bn.running_mean, 
            self.bn.running_var
        )