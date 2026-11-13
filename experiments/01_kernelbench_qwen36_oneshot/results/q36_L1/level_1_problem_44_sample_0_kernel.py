import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

avg_pool1d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void avg_pool1d_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int batch_size,
    int in_channels,
    int input_length,
    int output_length,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * in_channels * output_length;
    if (idx >= total) return;

    int j = idx % output_length;
    int c = (idx / output_length) % in_channels;
    int n = idx / (in_channels * output_length);

    int x_base = (n * in_channels + c) * input_length;
    int y_base = (n * in_channels + c) * output_length;

    float sum = 0.0f;
    int start = j * stride - padding;
    for (int i = start; i < start + kernel_size; ++i) {
        if (i >= 0 && i < input_length) {
            sum += x[x_base + i];
        }
    }
    y[y_base + j] = sum * (1.0f / kernel_size);
}

torch::Tensor avg_pool1d_cuda(torch::Tensor x, int kernel_size, int stride, int padding) {
    auto batch_size = x.size(0);
    auto in_channels = x.size(1);
    auto input_length = x.size(2);
    auto output_length = (input_length + 2 * padding - kernel_size) / stride + 1;

    auto y = torch::empty({batch_size, in_channels, output_length}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * in_channels * output_length;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    avg_pool1d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        batch_size,
        in_channels,
        input_length,
        output_length,
        kernel_size,
        stride,
        padding
    );

    return y;
}
"""

avg_pool1d_cpp_source = "torch::Tensor avg_pool1d_cuda(torch::Tensor x, int kernel_size, int stride, int padding);"

avg_pool1d = load_inline(
    name="avg_pool1d",
    cpp_sources=avg_pool1d_cpp_source,
    cuda_sources=avg_pool1d_cuda_source,
    functions=["avg_pool1d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.avg_pool = avg_pool1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool.avg_pool1d_cuda(x, self.kernel_size, self.stride, self.padding)