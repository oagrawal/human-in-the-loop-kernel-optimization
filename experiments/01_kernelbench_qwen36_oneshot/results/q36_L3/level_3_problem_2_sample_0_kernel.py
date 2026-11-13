import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

linear_relu_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 16

__global__ void linear_relu_kernel(const float* x, const float* weight, const float* bias, float* out, int M, int N, int K) {
    __shared__ float s_x[BLOCK_M][BLOCK_K];
    __shared__ float s_w[BLOCK_N][BLOCK_K];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row_offset = bx * BLOCK_M + tx;
    int col_offset = by * BLOCK_N + ty;

    float sum = 0.0f;

    for (int k = 0; k < K; k += BLOCK_K) {
        if (row_offset < M && (k + ty) < K) {
            s_x[tx][ty] = x[row_offset * K + k + ty];
        } else {
            s_x[tx][ty] = 0.0f;
        }

        if (col_offset < N && (k + tx) < K) {
            s_w[ty][tx] = weight[col_offset * K + k + tx];
        } else {
            s_w[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int p = 0; p < BLOCK_K; ++p) {
            sum += s_x[tx][p] * s_w[ty][p];
        }

        __syncthreads();
    }

    if (row_offset < M && col_offset < N) {
        float val = sum + bias[col_offset];
        out[row_offset * N + col_offset] = val > 0.0f ? val : 0.0f;
    }
}

torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto M = x.size(0);
    auto N = weight.size(0);
    auto K = x.size(1);

    auto out = torch::zeros({M, N}, x.options());

    const int block_size_x = BLOCK_M;
    const int block_size_y = BLOCK_N;
    dim3 block(block_size_x, block_size_y);
    dim3 grid((M + BLOCK_M - 1) / BLOCK_M, (N + BLOCK_N - 1) / BLOCK_N);

    linear_relu_kernel<<<grid, block>>>(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), M, N, K);

    return out;
}
"""

linear_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 16

__global__ void linear_kernel(const float* x, const float* weight, const float* bias, float* out, int M, int N, int K) {
    __shared__ float s_x[BLOCK_M][BLOCK_K];
    __shared__ float s_w[BLOCK_N][BLOCK_K];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row_offset = bx * BLOCK_M + tx;
    int col_offset = by * BLOCK_N + ty;

    float sum = 0.0f;

    for (int k = 0; k < K; k += BLOCK_K) {
        if (row_offset < M && (k + ty) < K) {
            s_x[tx][ty] = x[row_offset * K + k + ty];
        } else {
            s_x[tx][ty] = 0.0f;
        }

        if (col_offset < N && (k + tx) < K) {
            s_w[ty][tx] = weight[col_offset * K + k + tx];
        } else {
            s_w[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int p = 0; p < BLOCK_K; ++p) {
            sum += s_x[tx][p] * s_w[ty][p];
        }

        __syncthreads();
    }

    if (row_offset < M && col_offset < N) {
        out[row_offset * N + col_offset] = sum + bias[col_offset];
    }
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto M = x.size(0);
    auto N = weight.size(0);
    auto K = x.size(1);

    auto out = torch::zeros({M, N}, x.options());

    const int block_size_x = BLOCK_M;
    const int block_size_y = BLOCK_N;
    dim3 block(block_size_x, block_size_y);
    dim3 grid((M + BLOCK_M - 1) / BLOCK_M, (N + BLOCK_N - 1) / BLOCK_N);

    linear_kernel<<<grid, block>>>(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), M, N, K);

    return out;
}
"""

linear_relu_cpp_source = "torch::Tensor linear_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"
linear_cpp_source = "torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

linear_relu = load_inline(
    name="linear_relu",
    cpp_sources=linear_relu_cpp_source,
    cuda_sources=linear_relu_cuda_source,
    functions=["linear_relu_cuda"],
    extra_cflags=["-O3"],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O3"]
)

linear = load_inline(
    name="linear",
    cpp_sources=linear_cpp_source,
    cuda_sources=linear_cuda_source,
    functions=["linear_cuda"],
    extra_cflags=["-O3"],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O3"]
)

class LinearReLU(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return linear_relu.linear_relu_cuda(x, self.weight, self.bias)

class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return linear.linear_cuda(x, self.weight, self.bias)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super().__init__()
        layers = []
        current_input_size = input_size
        for hidden_size in hidden_layer_sizes:
            layers.append(LinearReLU(current_input_size, hidden_size))
            current_input_size = hidden_size
        layers.append(Linear(current_input_size, output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)