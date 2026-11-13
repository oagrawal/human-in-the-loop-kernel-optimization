import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gru_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gru_layer_forward_kernel(
    const float* x, const float* h_prev,
    const float* W_ih, const float* W_hh,
    const float* b_ih, const float* b_hh,
    float* h_curr, float* output,
    int seq_len, int batch_size, int input_size, int hidden_size
) {
    int dir = blockIdx.x;
    int batch = blockIdx.y;
    int t = blockIdx.z;
    int tid = threadIdx.x;

    if (dir >= 2 || batch >= batch_size || t >= seq_len) return;

    const float* x_t = x + t * batch_size * input_size + batch * input_size;
    const float* h_in = h_prev + dir * batch_size * hidden_size + batch * hidden_size;
    float* h_out = h_curr + dir * batch_size * hidden_size + batch * hidden_size;

    int dir_offset = dir * 3 * hidden_size;
    const float* W_z = W_ih + dir_offset * input_size;
    const float* W_r = W_ih + (dir_offset + hidden_size) * input_size;
    const float* W_n = W_ih + (dir_offset + 2 * hidden_size) * input_size;

    const float* U_z = W_hh + dir_offset * hidden_size;
    const float* U_r = W_hh + (dir_offset + hidden_size) * hidden_size;
    const float* U_n = W_hh + (dir_offset + 2 * hidden_size) * hidden_size;

    float b_z = b_ih[dir_offset];
    float b_r = b_ih[dir_offset + hidden_size];
    float b_n = b_ih[dir_offset + 2 * hidden_size];
    float bzh = b_hh[dir_offset];
    float rhh = b_hh[dir_offset + hidden_size];
    float nhh = b_hh[dir_offset + 2 * hidden_size];

    __shared__ float s_x[256];
    __shared__ float s_h[256];
    __shared__ float s_z[256];
    __shared__ float s_r[256];
    __shared__ float s_n[256];

    if (tid < input_size) s_x[tid] = x_t[tid];
    if (tid < hidden_size) s_h[tid] = h_in[tid];
    __syncthreads();

    if (tid < hidden_size) {
        // Update gate
        float z = b_z + bzh;
        for(int i=0; i<input_size; i++) z += W_z[tid * input_size + i] * s_x[i];
        for(int i=0; i<hidden_size; i++) z += U_z[tid * hidden_size + i] * s_h[i];
        s_z[tid] = 1.0f / (1.0f + expf(-z));

        // Reset gate
        float r = b_r + rhh;
        for(int i=0; i<input_size; i++) r += W_r[tid * input_size + i] * s_x[i];
        for(int i=0; i<hidden_size; i++) r += U_r[tid * hidden_size + i] * s_h[i];
        s_r[tid] = 1.0f / (1.0f + expf(-r));

        // Candidate hidden state
        float n = b_n + nhh;
        for(int i=0; i<input_size; i++) n += W_n[tid * input_size + i] * s_x[i];
        for(int i=0; i<hidden_size; i++) n += U_n[tid * hidden_size + i] * (s_h[i] * s_r[tid]);
        s_n[tid] = tanhf(n);

        // Final hidden state
        h_out[tid] = (1.0f - s_z[tid]) * s_h[tid] + s_z[tid] * s_n[tid];

        // Write to output buffer
        output[t * batch_size * 2 * hidden_size + batch * 2 * hidden_size + dir * hidden_size + tid] = h_out[tid];
    }
}

torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor W_hh, torch::Tensor b_ih, torch::Tensor b_hh) {
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = h0.size(2);
    int num_layers = h0.size(0) / 2;

    auto output = torch::zeros({seq_len, batch_size, 2 * hidden_size}, x.options());
    auto h_n = h0.clone();

    const int block_size = 256;
    dim3 grid(2, batch_size, seq_len);
    dim3 block(block_size);

    for (int l = 0; l < num_layers; ++l) {
        int layer_offset = l * 2 * 3 * hidden_size;
        gru_layer_forward_kernel<<<grid, block>>>(
            x.data_ptr<float>(), h_n.data_ptr<float>() + l * 2 * batch_size * hidden_size,
            W_ih.data_ptr<float>() + layer_offset * input_size,
            W_hh.data_ptr<float>() + layer_offset * hidden_size,
            b_ih.data_ptr<float>() + layer_offset,
            b_hh.data_ptr<float>() + layer_offset,
            h_n.data_ptr<float>() + l * 2 * batch_size * hidden_size,
            output.data_ptr<float>(),
            seq_len, batch_size, input_size, hidden_size
        );
    }
    return output;
}
"""

gru_cpp_source = "torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor W_hh, torch::Tensor b_ih, torch::Tensor b_hh);"

gru_forward = load_inline(
    name="gru_forward",
    cpp_sources=gru_cpp_source,
    cuda_sources=gru_cuda_source,
    functions=["gru_forward_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=6, bias=True, batch_first=False):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_directions = 2
        
        # Initialize parameters matching nn.GRU weight layout
        self.W_ih = nn.Parameter(torch.randn(num_layers * self.num_directions * 3 * hidden_size, input_size))
        self.W_hh = nn.Parameter(torch.randn(num_layers * self.num_directions * 3 * hidden_size, hidden_size))
        self.b_ih = nn.Parameter(torch.zeros(num_layers * self.num_directions * 3 * hidden_size))
        self.b_hh = nn.Parameter(torch.zeros(num_layers * self.num_directions * 3 * hidden_size))
        
        # Initialize weights with Xavier uniform to match nn.GRU initialization
        nn.init.xavier_uniform_(self.W_ih)
        nn.init.xavier_uniform_(self.W_hh)
        
        self.gru_forward_op = gru_forward

    def forward(self, x, h0):
        return self.gru_forward_op(x, h0, self.W_ih, self.W_hh, self.b_ih, self.b_hh)