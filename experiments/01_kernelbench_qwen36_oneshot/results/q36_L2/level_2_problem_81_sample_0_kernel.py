import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_gemm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

#define BLOCK_M 64
#define BLOCK_N 64
#define TILE_K 64

__global__ void fused_gemm_swish_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features) 
{
    __shared__ float tile_x[BLOCK_M][TILE_K];
    __shared__ float tile_w[TILE_K][BLOCK_N];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int out_row = by * BLOCK_M + ty;
    int out_col = bx * BLOCK_N + tx;

    if (out_row >= batch_size || out_col >= out_features) {
        return;
    }

    float sum = 0.0f;

    for (int k = 0; k < in_features; k += TILE_K) {
        int x_col = k + tx;
        if (x_col < in_features) {
            tile_x[ty][tx] = x[out_row * in_features + x_col];
        } else {
            tile_x[ty][tx] = 0.0f;
        }

        int w_row = k + ty;
        if (w_row < in_features) {
            tile_w[ty][tx] = w[out_col * in_features + w_row];
        } else {
            tile_w[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int p = 0; p < TILE_K; ++p) {
            sum += tile_x[ty][p] * tile_w[p][tx];
        }

        __syncthreads();
    }

    sum += b[out_col];

    float sig = 0.5f * (tanhf(0.5f * sum) + 1.0f);
    sum = sum * sig * 0.5f;
    sum = fminf(fmaxf(sum, -1.0f), 1.0f);
    sum = tanhf(sum);

    out[out_row * out_features + out_col] = sum;
}

torch::Tensor fused_gemm_swish_tanh_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b) 
{
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = w.size(0);

    auto out = torch::empty({batch_size, out_features}, x.options());

    const int block_m = BLOCK_M;
    const int block_n = BLOCK_N;
    const int tile_k = TILE_K;

    dim3 block(block_n, block_m);
    dim3 grid((out_features + block_n - 1) / block_n, 
              (batch_size + block_m - 1) / block_m);

    fused_gemm_swish_tanh_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return out;
}
"""

fused_gemm_cpp_source = "torch::Tensor fused_gemm_swish_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);";

fused_gemm = load_inline(
    name="fused_gemm_swish_tanh",
    cpp_sources=fused_gemm_cpp_source,
    cuda_sources=fused_gemm_source,
    functions=["fused_gemm_swish_tanh_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.fused_op = fused_gemm.fused_gemm_swish_tanh_cuda

    def forward(self, x):
        return self.fused_op(x, self.gemm.weight, self.gemm.bias)