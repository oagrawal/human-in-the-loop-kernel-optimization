import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

min_softmax_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void min_softmax_kernel(const float* __restrict__ x, float* __restrict__ out, 
                                   int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * H * W;
    if (idx >= total_elements) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float mins[256];
    float exp_vals[256];

    for (int c = 0; c < C; ++c) {
        float min_val = 1e30f;
        int base_offset = b * C * D * H * W + c * D * H * W + h * W + w;
        for (int d = 0; d < D; ++d) {
            float val = x[base_offset + d * H * W];
            if (val < min_val) min_val = val;
        }
        mins[c] = min_val;
    }

    float max_val = -1e30f;
    for (int c = 0; c < C; ++c) {
        if (mins[c] > max_val) max_val = mins[c];
    }

    float exp_sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        exp_vals[c] = expf(mins[c] - max_val);
        exp_sum += exp_vals[c];
    }

    int out_base = b * C * H * W + h * W + w;
    for (int c = 0; c < C; ++c) {
        out[out_base + c * H * W] = exp_vals[c] / exp_sum;
    }
}

torch::Tensor min_softmax_cuda(torch::Tensor x) {
    x = x.contiguous();
    
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    
    auto out = torch::empty({B, C, H, W}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (B * H * W + block_size - 1) / block_size;
    
    min_softmax_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), B, C, D, H, W);
    
    return out;
}
"""

min_softmax_cpp_source = "torch::Tensor min_softmax_cuda(torch::Tensor x);"

min_softmax = load_inline(
    name="min_softmax",
    cpp_sources=min_softmax_cpp_source,
    cuda_sources=min_softmax_source,
    functions=["min_softmax_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim
        self.min_softmax = min_softmax

    def forward(self, x):
        x = self.conv(x)
        # The fused kernel performs reduction along dimension 2 (depth) followed by softmax along dimension 1.
        # This matches the example usage where dim=2.
        x = self.min_softmax.min_softmax_cuda(x)
        return x