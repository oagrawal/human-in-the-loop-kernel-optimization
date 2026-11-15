import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
__global__ void fused_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    float* __restrict__ out,
    int batch_size,
    int input_size,
    int hidden_size,
    int output_size)
{
    int idx = blockIdx.x;
    if (idx >= batch_size) return;

    const float* x_row = x + idx * input_size;
    
    // Local stack array for hidden activations (avoids global memory traffic)
    float hidd[4096];
    
    // Pass 1: Linear1 + Sigmoid
    for (int j = 0; j < hidden_size; ++j) {
        float val = 0.0f;
        const float* w1_col = w1 + j * input_size;
        #pragma unroll
        for (int k = 0; k < input_size; ++k) {
            val += x_row[k] * w1_col[k];
        }
        val += b1[j];
        hidd[j] = 1.0f / (1.0f + expf(-val));
    }

    // Pass 2: Linear2 + Numerically Stable LogSumExp
    float max_val = -1e30f;
    for (int j = 0; j < output_size; ++j) {
        float val = 0.0f;
        const float* w2_col = w2 + j * hidden_size;
        #pragma unroll
        for (int k = 0; k < hidden_size; ++k) {
            val += hidd[k] * w2_col[k];
        }
        val += b2[j];
        if (val > max_val) max_val = val;
    }
    
    float sum_exp = 0.0f;
    for (int j = 0; j < output_size; ++j) {
        float val = 0.0f;
        const float* w2_col = w2 + j * hidden_size;
        #pragma unroll
        for (int k = 0; k < hidden_size; ++k) {
            val += hidd[k] * w2_col[k];
        }
        val += b2[j];
        sum_exp += expf(val - max_val);
    }
    
    out[idx] = logf(sum_exp) + max_val;
}
"""

cpp_source = r"""
#include <torch/extension.h>

__global__ void fused_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    float* __restrict__ out,
    int batch_size,
    int input_size,
    int hidden_size,
    int output_size);

void fused_forward_kernel_cpu(
    at::Tensor x,
    at::Tensor w1,
    at::Tensor b1,
    at::Tensor w2,
    at::Tensor b2,
    at::Tensor out,
    int batch_size,
    int input_size,
    int hidden_size,
    int output_size) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_forward_kernel<<<batch_size, 1, 0, stream>>>(
        x.data_ptr<float>(),
        w1.data_ptr<float>(),
        b1.data_ptr<float>(),
        w2.data_ptr<float>(),
        b2.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size,
        output_size
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_forward_kernel", &fused_forward_kernel_cpu, "Fused forward pass");
}
"""

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        
        # Compile and load the fused CUDA kernel once
        self.custom_fwd = load_inline(
            name='fused_fwd',
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            extra_cflags=['-O3'],
            extra_cuda_cflags=['--use_fast_math', '-O3'],
            verbose=False
        )

    def forward(self, x):
        device = x.device
        # Ensure contiguous memory layout for optimal coalesced access
        x = x.contiguous()
        w1 = self.linear1.weight.contiguous().to(device)
        b1 = self.linear1.bias.to(device)
        w2 = self.linear2.weight.contiguous().to(device)
        b2 = self.linear2.bias.to(device)
        
        # Allocate output tensor
        out = torch.empty(x.size(0), device=device, dtype=torch.float32)
        
        # Launch fused kernel
        self.custom_fwd.fused_forward_kernel(
            x, w1, b1, w2, b2, out,
            x.size(0), x.size(1), 
            self.linear1.out_features, self.linear2.out_features
        )
        return out
