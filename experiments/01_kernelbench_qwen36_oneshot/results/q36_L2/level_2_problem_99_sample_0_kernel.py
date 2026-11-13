import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ float gelu_approx(float x) {
    float cdf = 0.5f * (1.0f + tanhf(sqrtf(2.0f / 3.14159265358979323846f) * (x + 0.044715f * x * x * x)));
    return x * cdf;
}

__global__ void fused_linear_gelu_softmax_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features)
{
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int elements_per_thread = out_features / num_threads;

    float local_max = -1e38f;

    // First pass: compute GELU and find local max
    for (int i = 0; i < elements_per_thread; i++) {
        int out_idx = tid * elements_per_thread + i;
        float val = 0.0f;
        const float* x_row = x + batch_idx * in_features;
        const float* w_row = weight + out_idx * in_features;
        for (int k = 0; k < in_features; k++) {
            val += x_row[k] * w_row[k];
        }
        val += bias[out_idx];
        float g = gelu_approx(val);
        if (g > local_max) local_max = g;
    }

    __shared__ float s_max[1024];
    s_max[tid] = local_max;
    __syncthreads();

    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid])
                s_max[tid] = s_max[tid + stride];
        }
        __syncthreads();
    }
    float row_max = s_max[0];
    __syncthreads();

    // Second pass: compute exp, store temporarily, and find local sum
    float local_exp_sum = 0.0f;
    for (int i = 0; i < elements_per_thread; i++) {
        int out_idx = tid * elements_per_thread + i;
        float val = 0.0f;
        const float* x_row = x + batch_idx * in_features;
        const float* w_row = weight + out_idx * in_features;
        for (int k = 0; k < in_features; k++) {
            val += x_row[k] * w_row[k];
        }
        val += bias[out_idx];
        float g = gelu_approx(val);
        float e = expf(g - row_max);
        local_exp_sum += e;
        out[batch_idx * out_features + out_idx] = e;
    }

    __shared__ float s_sum[1024];
    s_sum[tid] = local_exp_sum;
    __syncthreads();

    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    float row_sum = s_sum[0];
    __syncthreads();

    // Third pass: normalize
    for (int i = 0; i < elements_per_thread; i++) {
        int out_idx = tid * elements_per_thread + i;
        out[batch_idx * out_features + out_idx] /= row_sum;
    }
}

torch::Tensor fused_linear_gelu_softmax_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = x.size(0);
    int in_features = x.size(1);
    int out_features = weight.size(0);

    auto out = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 1024;
    const int grid_size = batch_size;

    fused_linear_gelu_softmax_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return out;
}
"""

fused_cpp = "torch::Tensor fused_linear_gelu_softmax_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_module = load_inline(
    name="fused_linear_gelu_softmax",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_linear_gelu_softmax_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.fused_op = fused_module.fused_linear_gelu_softmax_cuda

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        return self.fused_op(x, weight, bias)


batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features).cuda()]

def get_init_inputs():
    return [in_features, out_features]