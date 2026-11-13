import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* x, float bias, float* out, int B, int C, int H, int W) {
    int w = blockIdx.x;
    int b_base = blockIdx.y * blockDim.y;
    int h = threadIdx.x;
    int b_local = threadIdx.y;
    int b = b_base + b_local;

    if (w >= W || b >= B) return;

    // Compute minimum over channel dimension (dim=1)
    float min_val = x[b * C * H * W + 0 * H * W + h * W + w];
    for (int c = 1; c < C; ++c) {
        float val = x[b * C * H * W + c * H * W + h * W + w];
        if (val < min_val) min_val = val;
    }

    // Shared memory for reduction over height dimension (dim=2)
    extern __shared__ float shared_mem[];
    float* shared_min = shared_mem;
    shared_min[h] = min_val;
    __syncthreads();

    // Parallel reduction for minimum over H
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (h < stride) {
            if (shared_min[h] > shared_min[h + stride]) {
                shared_min[h] = shared_min[h + stride];
            }
        }
        __syncthreads();
    }

    if (h == 0) {
        float result = shared_min[0];
        // GELU activation approximation
        float gelu_val = 0.5f * result * (1.0f + tanhf(sqrtf(2.0f / 3.141592653589793f) * (result + 0.044715f * result * result * result)));
        out[b * W + w] = gelu_val + bias;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty({B, W}, x.options());
    float bias_val = bias.data_ptr<float>()[0];

    int blocks_y = (B + 3) / 4;
    dim3 block(H, 4);
    dim3 grid(W, blocks_y);
    size_t shared_mem_size = H * sizeof(float);

    fused_ops_kernel<<<grid, block, shared_mem_size>>>(x.data_ptr<float>(), bias_val, out.data_ptr<float>(), B, C, H, W);

    return out.view({B, 1, 1, W});
}
"""

fused_cpp = "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_ops_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.fused_ops.fused_ops_cuda(x, self.bias)
        return x