import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

custom_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits>

__global__ void logsumexp_relu_kernel(const float* __restrict__ input, float* __restrict__ output, int channels, int stride_c, int stride_d, int stride_h, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int b = idx / stride_c;
    int rem = idx % stride_c;
    int d = rem / stride_d;
    rem = rem % stride_d;
    int h = rem / stride_h;
    int w = rem % stride_h;

    int base = b * stride_c + d * stride_d + h * stride_h + w;

    float max_val = -std::numeric_limits<float>::infinity();
    const float* ptr = input + base;
    for (int c = 0; c < channels; ++c) {
        float val = ptr[c * stride_c];
        if (val > max_val) max_val = val;
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < channels; ++c) {
        float val = ptr[c * stride_c];
        sum_exp += expf(val - max_val);
    }
    float lse = logf(sum_exp) + max_val;

    output[idx] = fmaxf(0.0f, lse);
}

torch::Tensor logsumexp_relu_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be FP32");

    input = input.contiguous();

    auto batch = input.size(0);
    auto channels = input.size(1);
    auto depth = input.size(2);
    auto height = input.size(3);
    auto width = input.size(4);

    auto output = torch::empty({batch, 1, depth, height, width}, torch::dtype(torch::kFloat32).device(torch::kCUDA));

    int stride_c = depth * height * width;
    int stride_d = height * width;
    int stride_h = width;
    int total_elements = batch * depth * height * width;

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    logsumexp_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), channels, stride_c, stride_d, stride_h, total_elements);

    return output;
}
"""

custom_cpp_source = "torch::Tensor logsumexp_relu_cuda(torch::Tensor input);"

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=custom_cpp_source,
    cuda_sources=custom_cuda_source,
    functions=["logsumexp_relu_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.max_pool(x)
        x = custom_ops.logsumexp_relu_cuda(x)
        return x

def get_inputs():
    return [torch.rand(4, 32, 32, 128, 128).cuda()]

def get_init_inputs():
    return [32, 64, 3, 1, 1]