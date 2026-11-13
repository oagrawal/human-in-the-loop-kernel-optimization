import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <cuda_runtime.h>
#include <math.h>

__global__ void post_process_kernel(const float* x, const float* bias, float* out, int B, int C, int H, int W) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int total_pixels = H * W;
    int stride = blockDim.x;

    __shared__ float s_exp[1024];
    float my_exp = 0.0f;

    if (tid < C) {
        float sum = 0.0f;
        for (int i = tid; i < total_pixels; i += stride) {
            sum += x[b * C * total_pixels + tid * total_pixels + i];
        }
        float mean = sum / (float)total_pixels;
        float val = mean + bias[tid];
        my_exp = expf(val);
    }

    if (tid < C) {
        s_exp[tid] = my_exp;
    }
    __syncthreads();

    for (int s = stride / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < C) {
            s_exp[tid] += s_exp[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[b] = logf(s_exp[0]) * 10.0f;
    }
}
"""

cpp_source = """
#include <torch/extension.h>

void post_process_kernel(const float* x, const float* bias, float* out, int B, int C, int H, int W);

torch::Tensor post_process_cuda(torch::Tensor x, torch::Tensor bias) {
    x = x.contiguous();
    bias = bias.contiguous();

    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty({B, 1}, x.options());

    const int block_size = 256;
    dim3 grid(B);
    dim3 block(block_size);

    post_process_kernel<<<grid, block>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W);
    return out;
}
"""

post_process_module = load_inline(
    name="post_process",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["post_process_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = post_process_module.post_process_cuda(x, self.bias)
        return x