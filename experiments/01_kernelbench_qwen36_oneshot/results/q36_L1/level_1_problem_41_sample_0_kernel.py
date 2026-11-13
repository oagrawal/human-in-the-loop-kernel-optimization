import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

maxpool1d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void maxpool1d_kernel(const float* __restrict__ input, float* __restrict__ output, int batch_size, int features, int input_len, int out_len, int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * features * out_len;
    if (idx >= total) return;

    int o = idx % out_len;
    int f = (idx / out_len) % features;
    int n = idx / (features * out_len);

    int input_start = o * stride - padding;
    int input_end = input_start + dilation * (kernel_size - 1);

    float max_val = -FLT_MAX;
    for (int k = 0; k < kernel_size; ++k) {
        int in_idx = input_start + k * dilation;
        if (in_idx >= 0 && in_idx < input_len) {
            float val = input[(n * features + f) * input_len + in_idx];
            if (val > max_val) max_val = val;
        }
    }
    output[idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation) {
    auto batch_size = x.size(0);
    auto features = x.size(1);
    auto input_len = x.size(2);

    int out_len = (input_len + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    if (out_len < 0) out_len = 0;

    auto output = torch::empty({batch_size, features, out_len}, x.options());

    const int block_size = 256;
    int total = batch_size * features * out_len;
    int num_blocks = (total + block_size - 1) / block_size;

    maxpool1d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), output.data_ptr<float>(), batch_size, features, input_len, out_len, kernel_size, stride, padding, dilation);

    return output;
}
"""

maxpool1d_cpp_source = "torch::Tensor maxpool1d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation);"

maxpool1d = load_inline(
    name="maxpool1d",
    cpp_sources=maxpool1d_cpp_source,
    cuda_sources=maxpool1d_cuda_source,
    functions=["maxpool1d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool1d.maxpool1d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)