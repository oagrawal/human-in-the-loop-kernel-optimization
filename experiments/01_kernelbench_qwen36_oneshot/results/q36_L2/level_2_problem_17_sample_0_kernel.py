import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Instance Normalization and Division
inst_norm_divide_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void inst_norm_divide_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float divide_by,
    float eps,
    int batch_size,
    int channels,
    int height,
    int width
) {
    int batch_idx = blockIdx.x;
    int ch_idx = threadIdx.x;
    int spatial_size = height * width;

    if (batch_idx >= batch_size || ch_idx >= channels) return;

    const float* in_ptr = input + batch_idx * channels * spatial_size + ch_idx * spatial_size;
    float* out_ptr = output + batch_idx * channels * spatial_size + ch_idx * spatial_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // First pass: compute mean and variance
    for (int i = 0; i < spatial_size; ++i) {
        float val = in_ptr[i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / spatial_size;
    float var = sum_sq / spatial_size - mean * mean;
    float inv_std = rsqrtf(var + eps);
    
    float w = weight[ch_idx];
    float b = bias[ch_idx];
    float inv_div = 1.0f / divide_by;

    // Second pass: normalize and divide
    for (int i = 0; i < spatial_size; ++i) {
        float val = in_ptr[i];
        float normalized = (val - mean) * inv_std;
        out_ptr[i] = (normalized * w + b) * inv_div;
    }
}

torch::Tensor inst_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divide_by
) {
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto eps = 1e-5f;

    auto output = torch::empty_like(input);

    const int block_size = channels;
    const int num_blocks = batch_size;

    inst_norm_divide_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divide_by,
        eps,
        batch_size,
        channels,
        height,
        width
    );

    return output;
}
"""

inst_norm_divide_cpp_source = (
    "torch::Tensor inst_norm_divide_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divide_by);"
)

# Compile the inline CUDA code
inst_norm_divide = load_inline(
    name="inst_norm_divide",
    cpp_sources=inst_norm_divide_cpp_source,
    cuda_sources=inst_norm_divide_source,
    functions=["inst_norm_divide_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, applies a custom fused Instance Normalization + Division,
    and returns the result.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divide_by) -> None:
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by
        self.inst_norm_div_op = inst_norm_divide

    def forward(self, x):
        x = self.conv(x)
        # Use custom CUDA operator for InstanceNorm + Division
        x = self.inst_norm_div_op.inst_norm_divide_cuda(
            x, 
            self.instance_norm.weight, 
            self.instance_norm.bias, 
            self.divide_by
        )
        return x


def get_inputs():
    return [torch.rand(128, 64, 128, 128).cuda()]

def get_init_inputs():
    return [64, 128, 3, 2.0]