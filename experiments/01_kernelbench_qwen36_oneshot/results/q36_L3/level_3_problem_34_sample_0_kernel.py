import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

rnn_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void rnn_forward_kernel(
    const float* x,
    const float* h0,
    const float* W_i2h,
    const float* b_i2h,
    const float* W_h2o,
    const float* b_h2o,
    float* outputs,
    int seq_len,
    int batch_size,
    int input_size,
    int hidden_size,
    int output_size
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    
    float current_h[256];
    #pragma unroll
    for (int i = 0; i < hidden_size; ++i) {
        current_h[i] = h0[b * hidden_size + i];
    }
    
    for (int t = 0; t < seq_len; ++t) {
        const float* x_t = x + t * batch_size * input_size + b * input_size;
        
        float h_new[256];
        #pragma unroll
        for (int i = 0; i < hidden_size; ++i) {
            float sum = b_i2h[i];
            #pragma unroll
            for (int j = 0; j < input_size; ++j) {
                sum += W_i2h[i * (input_size + hidden_size) + j] * x_t[j];
            }
            #pragma unroll
            for (int j = 0; j < hidden_size; ++j) {
                sum += W_i2h[i * (input_size + hidden_size) + input_size + j] * current_h[j];
            }
            h_new[i] = tanhf(sum);
        }
        
        float* out = outputs + t * batch_size * output_size + b * output_size;
        #pragma unroll
        for (int i = 0; i < output_size; ++i) {
            float sum = b_h2o[i];
            #pragma unroll
            for (int j = 0; j < hidden_size; ++j) {
                sum += W_h2o[i * hidden_size + j] * h_new[j];
            }
            out[i] = sum;
        }
        
        #pragma unroll
        for (int i = 0; i < hidden_size; ++i) {
            current_h[i] = h_new[i];
        }
    }
}

torch::Tensor rnn_forward_cuda(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor W_i2h,
    torch::Tensor b_i2h,
    torch::Tensor W_h2o,
    torch::Tensor b_h2o
) {
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = W_i2h.size(0);
    int output_size = W_h2o.size(0);
    
    auto outputs = torch::zeros({seq_len, batch_size, output_size}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;
    
    rnn_forward_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        h0.data_ptr<float>(),
        W_i2h.data_ptr<float>(),
        b_i2h.data_ptr<float>(),
        W_h2o.data_ptr<float>(),
        b_h2o.data_ptr<float>(),
        outputs.data_ptr<float>(),
        seq_len,
        batch_size,
        input_size,
        hidden_size,
        output_size
    );
    
    return outputs;
}
"""

rnn_cpp_source = "torch::Tensor rnn_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_i2h, torch::Tensor b_i2h, torch::Tensor W_h2o, torch::Tensor b_h2o);"

rnn_module = load_inline(
    name="rnn_forward",
    cpp_sources=rnn_cpp_source,
    cuda_sources=rnn_source,
    functions=["rnn_forward_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        
    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        outputs = rnn_module.rnn_forward_cuda(
            x,
            h0,
            self.i2h.weight,
            self.i2h.bias,
            self.h2o.weight,
            self.h2o.bias
        )
        return outputs