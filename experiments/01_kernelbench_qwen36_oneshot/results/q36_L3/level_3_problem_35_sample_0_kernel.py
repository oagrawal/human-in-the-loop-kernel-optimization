import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LSTM + Linear fusion
lstm_linear_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float tanh_val(float x) {
    float ex = expf(x);
    float enx = expf(-x);
    return (ex - enx) / (ex + enx);
}

__global__ void lstm_linear_kernel(
    const float* x,
    const float* h0,
    const float* c0,
    const float** w_ih,
    const float** w_hh,
    const float** b_ih,
    const float** b_hh,
    const float* w_fc,
    const float* b_fc,
    float* out,
    int batch_size,
    int seq_len,
    int hidden_size,
    int input_size,
    int output_size,
    int num_layers
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int block_size = blockDim.x; // 4 * hidden_size
    int idx = threadIdx.x;

    // Shared memory for h and c at the last step
    __shared__ float sh[256];
    __shared__ float sc[256];

    // Registers for h and c
    float h[256];
    float c[256];

    // Initialize h and c from h0 and c0
    // Each thread handles one element of h and c
    for (int i = 0; i < hidden_size; ++i) {
        h[i] = h0[b * hidden_size + i];
        c[i] = c0[b * hidden_size + i];
    }

    // Loop over layers
    for (int l = 0; l < num_layers; ++l) {
        const float* w_ih_l = w_ih[l];
        const float* w_hh_l = w_hh[l];
        const float* b_ih_l = b_ih[l];
        const float* b_hh_l = b_hh[l];

        // Loop over sequence length
        for (int t = 0; t < seq_len; ++t) {
            // Compute gates
            // z = W_ih * x_t + W_hh * h + b_ih + b_hh
            // x_t is at x[b * seq_len * input_size + t * input_size + :]
            // h is in registers
            
            float z_i = 0.0f;
            float z_f = 0.0f;
            float z_g = 0.0f;
            float z_o = 0.0f;

            // Each thread computes one element of z
            // z has size 4 * hidden_size
            if (idx < 4 * hidden_size) {
                float sum_i = 0.0f;
                float sum_h = 0.0f;
                float bias = b_ih_l[idx] + b_hh_l[idx];

                // Compute W_ih * x_t
                for (int k = 0; k < input_size; ++k) {
                    sum_i += w_ih_l[idx * input_size + k] * x[b * seq_len * input_size + t * input_size + k];
                }

                // Compute W_hh * h
                for (int k = 0; k < hidden_size; ++k) {
                    sum_h += w_hh_l[idx * hidden_size + k] * h[k];
                }

                float z = sum_i + sum_h + bias;

                if (idx < hidden_size) {
                    z_i = sigmoid(z);
                } else if (idx < 2 * hidden_size) {
                    z_f = sigmoid(z);
                } else if (idx < 3 * hidden_size) {
                    z_g = tanh_val(z);
                } else {
                    z_o = sigmoid(z);
                }
            }

            // Synchronize to ensure all z values are computed
            __syncthreads();

            // Update c and h
            // c = f * c + i * g
            // h = o * tanh(c)
            float new_c = 0.0f;
            float new_h = 0.0f;

            if (idx < hidden_size) {
                new_c = z_f * c[idx] + z_i * z_g;
                new_h = z_o * tanh_val(new_c);
            }

            // Synchronize to ensure all new_c and new_h are computed
            __syncthreads();

            // Update h and c in registers
            if (idx < hidden_size) {
                c[idx] = new_c;
                h[idx] = new_h;
            }
        }
    }

    // Compute final output: out = h * w_fc + b_fc
    // Use shared memory to store h for final computation
    if (idx < hidden_size) {
        sh[idx] = h[idx];
        sc[idx] = c[idx]; // Not needed but for completeness
    }
    __syncthreads();

    if (idx < output_size) {
        float sum = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            sum += sh[k] * w_fc[idx * hidden_size + k];
        }
        out[b * output_size + idx] = sum + b_fc[idx];
    }
}
"""

lstm_linear_cpp_source = """
#include <torch/extension.h>
#include <vector>

torch::Tensor lstm_linear_forward_cuda(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor c0,
    std::vector<torch::Tensor> w_ih,
    std::vector<torch::Tensor> w_hh,
    std::vector<torch::Tensor> b_ih,
    std::vector<torch::Tensor> b_hh,
    torch::Tensor w_fc,
    torch::Tensor b_fc
) {
    auto batch_size = x.size(0);
    auto seq_len = x.size(1);
    auto hidden_size = h0.size(2);
    auto input_size = x.size(2);
    auto output_size = w_fc.size(0);
    auto num_layers = w_ih.size();

    auto out = torch::zeros({batch_size, output_size}, x.options());

    std::vector<const float*> w_ih_ptrs(num_layers);
    std::vector<const float*> w_hh_ptrs(num_layers);
    std::vector<const float*> b_ih_ptrs(num_layers);
    std::vector<const float*> b_hh_ptrs(num_layers);

    for (int i = 0; i < num_layers; ++i) {
        w_ih_ptrs[i] = w_ih[i].data_ptr<float>();
        w_hh_ptrs[i] = w_hh[i].data_ptr<float>();
        b_ih_ptrs[i] = b_ih[i].data_ptr<float>();
        b_hh_ptrs[i] = b_hh[i].data_ptr<float>();
    }

    const float* w_fc_ptr = w_fc.data_ptr<float>();
    const float* b_fc_ptr = b_fc.data_ptr<float>();

    int block_size = 4 * hidden_size;
    dim3 grid(batch_size);
    dim3 block(block_size);

    lstm_linear_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        h0.data_ptr<float>(),
        c0.data_ptr<float>(),
        w_ih_ptrs.data(),
        w_hh_ptrs.data(),
        b_ih_ptrs.data(),
        b_hh_ptrs.data(),
        w_fc_ptr,
        b_fc_ptr,
        out.data_ptr<float>(),
        batch_size,
        seq_len,
        hidden_size,
        input_size,
        output_size,
        num_layers
    );

    return out;
}

TORCH_LIBRARY(lstm_linear, m) {
    m.def("forward", lstm_linear_forward_cuda);
}
"""

# Compile the inline CUDA code
lstm_linear_module = load_inline(
    name="lstm_linear_module",
    cpp_sources=lstm_linear_cpp_source,
    cuda_sources=lstm_linear_source,
    functions=["lstm_linear_forward_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.input_size = input_size
        self.output_size = output_size
        self.dropout = dropout
        
        # Initialize weights manually to pass to CUDA kernel
        # LSTM weights: [num_layers, 4*hidden_size, input_size] for w_ih
        #               [num_layers, 4*hidden_size, hidden_size] for w_hh
        # LSTM biases:  [num_layers, 4*hidden_size] for b_ih
        #               [num_layers, 4*hidden_size] for b_hh
        # FC weights:    [output_size, hidden_size]
        # FC biases:     [output_size]
        
        self.w_ih = nn.ParameterList([
            nn.Parameter(torch.randn(4 * hidden_size, input_size))
            for _ in range(num_layers)
        ])
        self.w_hh = nn.ParameterList([
            nn.Parameter(torch.randn(4 * hidden_size, hidden_size))
            for _ in range(num_layers)
        ])
        self.b_ih = nn.ParameterList([
            nn.Parameter(torch.zeros(4 * hidden_size))
            for _ in range(num_layers)
        ])
        self.b_hh = nn.ParameterList([
            nn.Parameter(torch.zeros(4 * hidden_size))
            for _ in range(num_layers)
        ])
        
        self.fc_weight = nn.Parameter(torch.randn(output_size, hidden_size))
        self.fc_bias = nn.Parameter(torch.zeros(output_size))

    def forward(self, x, h0=None, c0=None):
        batch_size = x.size(0)
        seq_len = x.size(1)

        if h0 is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            h0 = h0.view(self.num_layers, batch_size, self.hidden_size)
            
        if c0 is None:
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=x.device)
        else:
            c0 = c0.view(self.num_layers, batch_size, self.hidden_size)

        # Extract weights for CUDA kernel
        w_ih = [p.data for p in self.w_ih]
        w_hh = [p.data for p in self.w_hh]
        b_ih = [p.data for p in self.b_ih]
        b_hh = [p.data for p in self.b_hh]
        
        fc_weight = self.fc_weight.data
        fc_bias = self.fc_bias.data

        # Call custom CUDA kernel
        out = lstm_linear_module.lstm_linear_forward_cuda(
            x, h0, c0, w_ih, w_hh, b_ih, b_hh, fc_weight, fc_bias
        )

        return out