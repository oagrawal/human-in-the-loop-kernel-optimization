import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void relu_maxpool2d_kernel(const float* x, float* out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H_out = H / 2;
    int W_out = W / 2;
    int total_out = N * C * H_out * W_out;
    if (idx < total_out) {
        int h_out = idx / (N * C * W_out);
        int w_out = (idx / (N * C)) % W_out;
        int c = (idx / N) % C;
        int n = idx % N;

        int base = n * C * H * W + c * H * W;
        int h_in = h_out * 2;
        int w_in = w_out * 2;

        float v1 = x[base + h_in * W + w_in];
        float v2 = x[base + h_in * W + w_in + 1];
        float v3 = x[base + (h_in + 1) * W + w_in];
        float v4 = x[base + (h_in + 1) * W + w_in + 1];

        float max_val = v1;
        if (v2 > max_val) max_val = v2;
        if (v3 > max_val) max_val = v3;
        if (v4 > max_val) max_val = v4;

        out[idx] = max_val > 0.0f ? max_val : 0.0f;
    }
}

torch::Tensor relu_maxpool2d_cuda(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto out = torch::empty({N, C, H/2, W/2}, x.options());
    int H_out = H/2;
    int W_out = W/2;
    int total_out = N * C * H_out * W_out;
    int block_size = 256;
    int num_blocks = (total_out + block_size - 1) / block_size;
    relu_maxpool2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    return out;
}

__global__ void linear_relu_kernel(const float* x, const float* weights, const float* bias, float* out, int M, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        int m = idx / N;
        int n = idx % N;
        float sum = bias[n];
        const float* x_row = x + m * K;
        const float* w_col = weights + n * K;
        for (int k = 0; k < K; ++k) {
            sum += x_row[k] * w_col[k];
        }
        out[idx] = sum > 0.0f ? sum : 0.0f;
    }
}

torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor weights, torch::Tensor bias) {
    auto M = x.size(0);
    auto K = x.size(1);
    auto N = weights.size(0);
    auto out = torch::empty({M, N}, x.options());
    int total = M * N;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    linear_relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), weights.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), M, N, K);
    return out;
}
"""

cpp_source = """
torch::Tensor relu_maxpool2d_cuda(torch::Tensor x);
torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor weights, torch::Tensor bias);
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["relu_maxpool2d_cuda", "linear_relu_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O2"],
)

class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(1, 6, 5, stride=1)
        self.conv2 = nn.Conv2d(6, 16, 5, stride=1)
        self.fc1 = nn.Linear(400, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = fused_ops.relu_maxpool2d_cuda(x)

        x = self.conv2(x)
        x = fused_ops.relu_maxpool2d_cuda(x)

        x = x.view(-1, 400)

        x = fused_ops.linear_relu_cuda(x, self.fc1.weight, self.fc1.bias)
        x = fused_ops.linear_relu_cuda(x, self.fc2.weight, self.fc2.bias)

        x = F.linear(x, self.fc3.weight, self.fc3.bias)
        return x