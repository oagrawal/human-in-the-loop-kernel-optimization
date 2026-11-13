import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_act_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

__device__ float gelu(float x) {
    float sqrt_2_over_pi = 0.7978845608028654f;
    float coeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + coeff * x * x * x)));
}

__global__ void fused_logsumexp_act_kernel(const float* input, float* output, int N, int D, float neg_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const float* ptr = input + idx * D;

        float max_val = -CUDART_INF_F;

        for (int i = 0; i < D; ++i) {
            if (ptr[i] > max_val) max_val = ptr[i];
        }

        float sum_exp = 0.0f;
        for (int i = 0; i < D; ++i) {
            sum_exp += expf(ptr[i] - max_val);
        }

        float x_lse = logf(sum_exp) + max_val;

        float x_act = (x_lse > 0.0f) ? x_lse : x_lse * neg_slope;
        x_act = (x_act > 0.0f) ? x_act : x_act * neg_slope;

        float x_gelu1 = gelu(x_act);
        float x_gelu2 = gelu(x_gelu1);

        output[idx] = x_gelu2;
    }
}

torch::Tensor fused_logsumexp_act_cuda(torch::Tensor input) {
    auto N = input.size(0);
    auto D = input.size(1);
    auto output = torch::empty({N, 1}, input.options());

    const int block_size = 256;
    const int num_blocks = (N + block_size - 1) / block_size;

    fused_logsumexp_act_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D, 0.01f);
    return output;
}
"""

fused_act_cpp_source = "torch::Tensor fused_logsumexp_act_cuda(torch::Tensor input);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_act_cpp_source,
    cuda_sources=fused_act_source,
    functions=["fused_logsumexp_act_cuda"],
    verbose=False,
    extra_cflags=["-std=c++14"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.linear(x)
        x = self.fused_ops.fused_logsumexp_act_cuda(x)
        return x