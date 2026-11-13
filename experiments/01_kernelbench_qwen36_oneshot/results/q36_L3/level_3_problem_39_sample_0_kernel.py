import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for GRU forward pass
gru_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ inline float tanh_act(float x) {
    return tanhf(x);
}

__global__ void gru_kernel(const float* x, const float* h0, 
                           const float* Wi, const float* Ri, const float* bi,
                           const float* Wf, const float* Rf, const float* bf,
                           const float* Wn, const float* Rn, const float* bn,
                           float* hn, int seq_len, int batch_size, int input_size, int hidden_size) {
    int b = blockIdx.x;
    if (b >= batch_size) return;
    
    extern __shared__ float smem[];
    float* smem_h = smem;
    float* smem_x = smem + hidden_size;
    
    int tid = threadIdx.x;
    
    // Load initial hidden state into shared memory
    if (tid < hidden_size) {
        smem_h[tid] = h0[b * hidden_size + tid];
    }
    __syncthreads();
    
    for (int t = 0; t < seq_len; ++t) {
        // Load input into shared memory
        if (tid < input_size) {
            smem_x[tid] = x[t * batch_size * input_size + b * input_size + tid];
        }
        __syncthreads();
        
        // Each thread computes one element of the new hidden state
        float h_new = 0.0f;
        
        // Compute update gate z
        float z_val = bi[tid];
        for (int j = 0; j < input_size; ++j) {
            z_val += Wi[tid * input_size + j] * smem_x[j];
        }
        for (int j = 0; j < hidden_size; ++j) {
            z_val += Ri[tid * hidden_size + j] * smem_h[j];
        }
        float z = sigmoid(z_val);
        
        // Compute reset gate r
        float r_val = bf[tid];
        for (int j = 0; j < input_size; ++j) {
            r_val += Wf[tid * input_size + j] * smem_x[j];
        }
        for (int j = 0; j < hidden_size; ++j) {
            r_val += Rf[tid * hidden_size + j] * smem_h[j];
        }
        float r = sigmoid(r_val);
        
        // Compute candidate hidden state n
        float n_val = bn[tid];
        for (int j = 0; j < input_size; ++j) {
            n_val += Wn[tid * input_size + j] * smem_x[j];
        }
        for (int j = 0; j < hidden_size; ++j) {
            n_val += Rn[tid * hidden_size + j] * (r * smem_h[j]);
        }
        float n = tanh_act(n_val);
        
        // Compute new hidden state
        h_new = (1.0f - z) * smem_h[tid] + z * n;
        
        // Store back to shared memory
        smem_h[tid] = h_new;
        __syncthreads();
    }
    
    // Store final hidden state to global memory
    if (tid < hidden_size) {
        hn[b * hidden_size + tid] = smem_h[tid];
    }
}

torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, 
                               torch::Tensor Wi, torch::Tensor Ri, torch::Tensor bi,
                               torch::Tensor Wf, torch::Tensor Rf, torch::Tensor bf,
                               torch::Tensor Wn, torch::Tensor Rn, torch::Tensor bn) {
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = h0.size(2);
    
    auto hn = torch::empty_like(h0);
    
    const int block_size = 256;
    const int grid_size = batch_size;
    const int shared_mem_size = (hidden_size + input_size) * sizeof(float);
    
    gru_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), h0.data_ptr<float>(),
        Wi.data_ptr<float>(), Ri.data_ptr<float>(), bi.data_ptr<float>(),
        Wf.data_ptr<float>(), Rf.data_ptr<float>(), bf.data_ptr<float>(),
        Wn.data_ptr<float>(), Rn.data_ptr<float>(), bn.data_ptr<float>(),
        hn.data_ptr<float>(), seq_len, batch_size, input_size, hidden_size
    );
    
    return hn;
}
"""

gru_cpp_source = (
    "torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, "
    "torch::Tensor Wi, torch::Tensor Ri, torch::Tensor bi, "
    "torch::Tensor Wf, torch::Tensor Rf, torch::Tensor bf, "
    "torch::Tensor Wn, torch::Tensor Rn, torch::Tensor bn);"
)

# Compile the inline CUDA code for GRU
gru_module = load_inline(
    name="gru_module",
    cpp_sources=gru_cpp_source,
    cuda_sources=gru_source,
    functions=["gru_forward_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        """
        :param input_size: The number of expected features in the input x
        :param hidden_size: The number of features in the hidden state h
        :param num_layers: Number of recurrent layers (default: 1)
        :param bias: If False, then the layer does not use bias weights b_ih and b_hh (default: True)
        :param batch_first: If True, then the input and output tensors are provided as (batch, seq, feature) (default: False)
        """
        super(ModelNew, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        
        # Initialize weights and biases
        self.register_parameter('weight_ih_l0', nn.Parameter(torch.randn(3 * hidden_size, input_size)))
        self.register_parameter('weight_hh_l0', nn.Parameter(torch.randn(3 * hidden_size, hidden_size)))
        if bias:
            self.register_parameter('bias_ih_l0', nn.Parameter(torch.zeros(3 * hidden_size)))
            self.register_parameter('bias_hh_l0', nn.Parameter(torch.zeros(3 * hidden_size)))
        else:
            self.register_parameter('bias_ih_l0', None)
            self.register_parameter('bias_hh_l0', None)
            
        # For multiple layers, we would need to handle them, but for simplicity we assume num_layers=1
        # or we can replicate the weights. Here we handle num_layers by repeating the forward pass.
        
    def forward(self, x, h0):
        """
        :param x: The input tensor, shape (seq_len, batch_size, input_size) if batch_first=False, otherwise (batch_size, seq_len, input_size)
        :param h_0: The initial hidden state for the input sequence, shape (num_layers * num_directions, batch_size, hidden_size) (default: None)
        :return: output, h_n
            - output: The output features (h_t) from the last layer of the GRU, for each t, shape (seq_len, batch_size, num_directions * hidden_size) if batch_first=False, otherwise (batch_size, seq_len, num_directions * hidden_size)
            - h_n: The hidden state for t = seq_len, shape (num_layers * num_directions, batch_size, hidden_size)
        """
        if self.batch_first:
            x = x.transpose(0, 1)
            
        output = x
        h_n = h0
        
        for layer in range(self.num_layers):
            # Unpack weights
            wi = self.weight_ih_l0[:self.hidden_size, :]
            ri = self.weight_hh_l0[:self.hidden_size, :]
            bi = self.bias_ih_l0[:self.hidden_size] if self.bias else torch.zeros(self.hidden_size, device=x.device)
            
            wf = self.weight_ih_l0[self.hidden_size:2*self.hidden_size, :]
            rf = self.weight_hh_l0[self.hidden_size:2*self.hidden_size, :]
            bf = self.bias_ih_l0[self.hidden_size:2*self.hidden_size] if self.bias else torch.zeros(self.hidden_size, device=x.device)
            
            wn = self.weight_ih_l0[2*self.hidden_size:, :]
            rn = self.weight_hh_l0[2*self.hidden_size:, :]
            bn = self.bias_ih_l0[2*self.hidden_size:] if self.bias else torch.zeros(self.hidden_size, device=x.device)
            
            # Call custom CUDA kernel
            h_n = gru_module.gru_forward_cuda(output, h_n, wi, ri, bi, wf, rf, bf, wn, rn, bn)
            output = h_n.unsqueeze(0)  # Keep output for next layer if needed
            
        if self.batch_first:
            output = output.transpose(0, 1)
            
        return output