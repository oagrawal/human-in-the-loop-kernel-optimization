import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_layernorm_gelu_scale_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n_groups,
    int channels,
    float eps, float scale) {
    int idx = blockIdx.x;
    if (idx >= n_groups) return;

    __shared__ float s_data[256];
    __shared__ float s_sum[256];
    __shared__ float s_sumsq[256];

    int tid = threadIdx.x;
    int block_size = blockDim.x;

    s_data[tid] = input[idx * channels + tid];
    __syncthreads();

    s_sum[tid] = s_data[tid];
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / channels;

    s_sumsq[tid] = (s_data[tid] - mean) * (s_data[tid] - mean);
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sumsq[tid] += s_sumsq[tid + stride];
        }
        __syncthreads();
    }
    float var = s_sumsq[0] / channels;
    float inv_std = rsqrtf(var + eps);

    float x = s_data[tid];
    float normed = (x - mean) * inv_std;
    float scaled = normed * weight[tid] + bias[tid];
    float gelu_out = scaled * 0.5f * (1.0f + tanhf(sqrtf(2.0f / 3.14159265f) * (scaled + 0.044715f * scaled * scaled * scaled)));
    output[idx * channels + tid] = gelu_out * scale;
}

torch::Tensor fused_layernorm_gelu_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float scale) {
    auto n_groups = static_cast<int>(input.numel() / input.size(1));
    auto channels = static_cast<int>(input.size(1));
    auto output = torch::empty_like(input);

    const int block_size = channels;
    const int num_blocks = n_groups;

    fused_layernorm_gelu_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n_groups, channels, eps, scale
    );
    return output;
}
"""

fused_cpp = "torch::Tensor fused_layernorm_gelu_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float scale);"

fused_lib = load_inline(
    name="fused_layernorm_gelu_scale",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_layernorm_gelu_scale_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.weight = nn.Parameter(torch.ones(out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.eps = eps
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_lib.fused_layernorm_gelu_scale_cuda(x, self.weight, self.bias, self.eps, self.scaling_factor)
        return x