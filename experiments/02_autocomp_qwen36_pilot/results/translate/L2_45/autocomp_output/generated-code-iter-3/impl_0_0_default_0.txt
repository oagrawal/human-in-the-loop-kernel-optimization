import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_code = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_model_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    float* __restrict__ out,
    int B, int I, int H, int O)
{
    int idx = blockIdx.x;
    if (idx >= B) return;

    extern __shared__ char sh_mem[];
    float* sh_h = (float*)sh_mem;
    float* sh_out = sh_h + H;

    const float* x_row = x + idx * I;

    // 1. Linear1 + Sigmoid
    for (int k = 0; k < H; ++k) {
        float sum = 0.0f;
        const float* w1_k = w1 + k * I;
        for (int i = 0; i < I; ++i) {
            sum += x_row[i] * w1_k[i];
        }
        sum += b1[k];
        
        // Numerically stable sigmoid
        if (sum > 0) {
            sh_h[k] = 1.0f / (1.0f + expf(-sum));
        } else {
            float exp_sum = expf(sum);
            sh_h[k] = exp_sum / (1.0f + exp_sum);
        }
    }

    // 2. Linear2
    for (int j = 0; j < O; ++j) {
        float sum = 0.0f;
        const float* w2_j = w2 + j * H;
        for (int k = 0; k < H; ++k) {
            sum += sh_h[k] * w2_j[k];
        }
        sum += b2[j];
        sh_out[j] = sum;
    }

    // 3. LogSumExp over dim=1 (output features)
    float max_val = sh_out[0];
    for (int j = 1; j < O; ++j) {
        if (sh_out[j] > max_val) max_val = sh_out[j];
    }
    float sum_exp = 0.0f;
    for (int j = 0; j < O; ++j) {
        sum_exp += expf(sh_out[j] - max_val);
    }
    out[idx] = logf(sum_exp) + max_val;
}

void fused_model_forward(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2,
    torch::Tensor out)
{
    int B = x.size(0);
    int I = x.size(1);
    int H = w1.size(0);
    int O = w2.size(0);

    int threads = 1;
    int blocks = B;
    size_t shared_mem_size = (H + O) * sizeof(float);

    fused_model_kernel<<<blocks, threads, shared_mem_size, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        w1.data_ptr<float>(),
        b1.data_ptr<float>(),
        w2.data_ptr<float>(),
        b2.data_ptr<float>(),
        out.data_ptr<float>(),
        B, I, H, O
    );
}
"""

cpp_code = r"""
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fused_model_forward, "Fused ModelNew forward pass");
}
"""

# Compile and load the custom extension
model_new_ext = load_inline(
    name='model_new_ext',
    cpp_sources=cpp_code,
    cuda_sources=cuda_code,
    functions=[],
    extra_cuda_cflags=['-O2', '-std=c++17'],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses Linear1, Sigmoid, Linear2, and LogSumExp
    into a single CUDA kernel to minimize global memory accesses.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1_weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.linear1_bias = nn.Parameter(torch.zeros(hidden_size))
        self.linear2_weight = nn.Parameter(torch.randn(output_size, hidden_size))
        self.linear2_bias = nn.Parameter(torch.zeros(output_size))

    def forward(self, x):
        B, I = x.shape
        H = self.linear1_weight.size(0)
        O = self.linear2_weight.size(0)
        
        # Pre-allocate output tensor to avoid allocation overhead during inference
        out = torch.empty(B, device=x.device, dtype=torch.float32)
        model_new_ext.forward(x, self.linear1_weight, self.linear1_bias, 
                              self.linear2_weight, self.linear2_bias, out)
        return out
