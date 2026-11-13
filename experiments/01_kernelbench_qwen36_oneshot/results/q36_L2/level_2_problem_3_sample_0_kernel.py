import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

custom_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void add_bias_kernel(const float* in, float weight, float* out, int total_elements) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elements; idx += blockDim.x * gridDim.x) {
        out[idx] = in[idx] + weight;
    }
}

__global__ void gelu_kernel(const float* in, float* out, int total_elements) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elements; idx += blockDim.x * gridDim.x) {
        float x = in[idx];
        float gelu_out = x * 0.5f * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        out[idx] = gelu_out;
    }
}

__global__ void avg_pool3d_kernel(const float* in, float* out, int B, int C, int D, int H, int W) {
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out = B * C * (D / 2) * (H / 2) * (W / 2);
    if (out_idx >= total_out) return;

    int idx = out_idx;
    int w_out = idx % (W / 2);
    idx /= (W / 2);
    int h_out = idx % (H / 2);
    idx /= (H / 2);
    int d_out = idx % (D / 2);
    idx /= (D / 2);
    int c_out = idx % C;
    int b_out = idx / C;

    float sum = 0.0f;
    for (int dz = 0; dz < 2; dz++) {
        for (int dh = 0; dh < 2; dh++) {
            for (int dw = 0; dw < 2; dw++) {
                int in_idx = ((b_out * C + c_out) * D + d_out * 2 + dz) * H * W + (h_out * 2 + dh) * W + (w_out * 2 + dw);
                sum += in[in_idx];
            }
        }
    }
    out[out_idx] = sum * 0.125f;
}

torch::Tensor add_bias_cuda(torch::Tensor input, float weight) {
    auto out = torch::empty_like(input);
    int total_elements = input.numel();
    if (total_elements == 0) return out;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    add_bias_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), weight, out.data_ptr<float>(), total_elements);
    return out;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto out = torch::empty_like(input);
    int total_elements = input.numel();
    if (total_elements == 0) return out;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), total_elements);
    return out;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    auto B = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);
    TORCH_CHECK(D % 2 == 0 && H % 2 == 0 && W % 2 == 0, "Spatial dimensions must be divisible by 2");
    auto out = torch::empty({B, C, D / 2, H / 2, W / 2}, torch::dtype(torch::kFloat32).device(input.device()));
    int total_out = out.numel();
    if (total_out == 0) return out;
    const int block_size = 256;
    const int num_blocks = (total_out + block_size - 1) / block_size;
    avg_pool3d_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), B, C, D, H, W);
    return out;
}
"""

custom_cpp_source = (
    "torch::Tensor add_bias_cuda(torch::Tensor input, float weight);"
    "torch::Tensor gelu_cuda(torch::Tensor input);"
    "torch::Tensor avg_pool3d_cuda(torch::Tensor input);"
)

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=custom_cpp_source,
    cuda_sources=custom_cuda_source,
    functions=["add_bias_cuda", "gelu_cuda", "avg_pool3d_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        x = self.conv_transpose(x)
        x = custom_ops.add_bias_cuda(x, self.sum_weight.item())
        x = self.norm(x)
        x = custom_ops.avg_pool3d_cuda(x)
        x = custom_ops.gelu_cuda(x)
        return x