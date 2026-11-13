import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_linear_norm_add_mul_kernel(
    const float* x, const float* y, const float* weight, const float* bias,
    float* out, float* z_buf,
    int batch_size, int in_features, int out_features, float eps) {

    int b = blockIdx.x;
    if (b >= batch_size) return;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    extern __shared__ float shm[];
    float* s_sum = shm;
    float* s_sum_sq = shm + num_threads;

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    // Pass 1: Compute z = weight @ x[b] + bias, accumulate sums
    for (int j = tid; j < out_features; j += num_threads) {
        float z = 0.0f;
        const float* w_row = weight + j * in_features;
        const float* x_b = x + b * in_features;
        for (int i = 0; i < in_features; ++i) {
            z += w_row[i] * x_b[i];
        }
        z += bias[j];
        z_buf[b * out_features + j] = z;

        local_sum += z;
        local_sum_sq += z * z;
    }

    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();

    // Block reduction for sum and sum_sq
    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }

    // Compute mean and variance
    float mean = s_sum[0] / out_features;
    float var = s_sum_sq[0] / out_features - mean * mean;
    if (var < 0.0f) var = 0.0f;
    float inv_std = rsqrtf(var + eps);

    // Pass 2: Normalize, add y, multiply by y
    for (int j = tid; j < out_features; j += num_threads) {
        float z = z_buf[b * out_features + j];
        float y_val = y[b * out_features + j];
        out[b * out_features + j] = ((z - mean) * inv_std + y_val) * y_val;
    }
}

torch::Tensor fused_linear_norm_add_mul_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = x.size(0);
    int in_features = x.size(1);
    int out_features = y.size(1);
    float eps = 1e-5f;

    auto out = torch::zeros({batch_size, out_features}, x.options());
    auto z_buf = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    fused_linear_norm_add_mul_kernel<<<num_blocks, block_size, block_size * 2 * sizeof(float)>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), z_buf.data_ptr<float>(),
        batch_size, in_features, out_features, eps);

    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_linear_norm_add_mul_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor weight, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_linear_norm_add_mul_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x, y):
        return fused_ops.fused_linear_norm_add_mul_cuda(
            x, y, self.linear.weight, self.linear.bias
        )