import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

gru_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void gru_forward_kernel(
    const float* x,
    const float* h0,
    const float* W_ih,
    const float* W_hh,
    const float* b_ih,
    const float* b_hh,
    float* hn,
    int seq_len,
    int batch_size,
    int input_size,
    int hidden_size
) {
    int batch_idx = blockIdx.y;
    int hidden_idx = threadIdx.x;

    extern __shared__ float shared_mem[];
    float* s_x = shared_mem;
    float* s_h = shared_mem + input_size;

    float h = h0[batch_idx * hidden_size + hidden_idx];

    for (int t = 0; t < seq_len; ++t) {
        if (threadIdx.x < input_size) {
            s_x[threadIdx.x] = x[t * batch_size * input_size + batch_idx * input_size + threadIdx.x];
        }
        if (threadIdx.x < hidden_size) {
            s_h[threadIdx.x] = h;
        }
        __syncthreads();

        float r_val = 0.0f;
        float z_val = 0.0f;
        float n_val = 0.0f;

        int r_row = hidden_idx;
        int z_row = hidden_idx + hidden_size;
        int n_row = hidden_idx + 2 * hidden_size;

        for (int i = 0; i < input_size; ++i) {
            r_val += s_x[i] * W_ih[r_row * input_size + i];
            z_val += s_x[i] * W_ih[z_row * input_size + i];
            n_val += s_x[i] * W_ih[n_row * input_size + i];
        }

        float h_r = 0.0f;
        float h_z = 0.0f;
        float h_n = 0.0f;
        for (int i = 0; i < hidden_size; ++i) {
            h_r += s_h[i] * W_hh[r_row * hidden_size + i];
            h_z += s_h[i] * W_hh[z_row * hidden_size + i];
            h_n += s_h[i] * W_hh[n_row * hidden_size + i];
        }

        float b_r = b_ih[r_row] + b_hh[r_row];
        float b_z = b_ih[z_row] + b_hh[z_row];
        float b_n = b_ih[n_row] + b_hh[n_row];

        float r = sigmoid(r_val + h_r + b_r);
        float z = sigmoid(z_val + h_z + b_z);
        float n = tanhf(n_val + r * (h_n + b_n));

        h = (1.0f - z) * n + z * h;
    }

    hn[batch_idx * hidden_size + hidden_idx] = h;
}

torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor W_hh, torch::Tensor b_ih, torch::Tensor b_hh) {
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = h0.size(1);

    auto hn = torch::zeros_like(h0);

    const int block_size = 256;
    const int num_blocks = batch_size;
    const int shared_mem_size = (input_size + hidden_size) * sizeof(float);

    gru_forward_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        x.data_ptr<float>(),
        h0.data_ptr<float>(),
        W_ih.data_ptr<float>(),
        W_hh.data_ptr<float>(),
        b_ih.data_ptr<float>(),
        b_hh.data_ptr<float>(),
        hn.data_ptr<float>(),
        seq_len,
        batch_size,
        input_size,
        hidden_size
    );

    return hn;
}
"""

gru_cpp_source = (
    "torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor W_hh, torch::Tensor b_ih, torch::Tensor b_hh);"
)

gru_op = load_inline(
    name="gru_forward",
    cpp_sources=gru_cpp_source,
    cuda_sources=gru_source,
    functions=["gru_forward_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias, batch_first, dropout=0, bidirectional=True)
        
    def forward(self, x, h0):
        batch_size = x.size(1)
        seq_len = x.size(0)
        hn = torch.zeros_like(h0)
        
        for l in range(self.num_layers):
            for direction in range(2):
                if direction == 0:
                    W_ih = self.gru.weight_ih_l0[l]
                    W_hh = self.gru.weight_hh_l0[l]
                    b_ih = self.gru.bias_ih_l0[l]
                    b_hh = self.gru.bias_hh_l0[l]
                    h_in = h0[l]
                    
                    hn[l] = gru_op.gru_forward_cuda(x, h_in, W_ih, W_hh, b_ih, b_hh)
                else:
                    W_ih = self.gru.weight_ih_reverse_l0[l]
                    W_hh = self.gru.weight_hh_reverse_l0[l]
                    b_ih = self.gru.bias_ih_reverse_l0[l]
                    b_hh = self.gru.bias_hh_reverse_l0[l]
                    h_in = h0[self.num_layers + l]
                    
                    x_rev = torch.flip(x, [0])
                    hn_rev = gru_op.gru_forward_cuda(x_rev, h_in, W_ih, W_hh, b_ih, b_hh)
                    hn[self.num_layers + l] = hn_rev
                
        return hn

def get_inputs():
    batch_size = 10
    seq_len = 512
    input_size = 128
    hidden_size = 256
    num_layers = 6
    return [torch.rand(seq_len, batch_size, input_size), torch.rand((num_layers*2, batch_size, hidden_size))]

def get_init_inputs():
    return [128, 256, 6]