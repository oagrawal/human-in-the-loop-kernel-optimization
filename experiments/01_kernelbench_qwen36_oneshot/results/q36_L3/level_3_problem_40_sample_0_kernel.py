import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gru_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gru_step_kernel(const float* x, const float* h, const float* W_ih, const float* b_ih, const float* W_hh, const float* b_hh, float* out, int batch_size, int in_size, int hidden_size) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= batch_size) return;

    const float* x_batch = x + batch_idx * in_size;
    const float* h_batch = h + batch_idx * hidden_size;
    float* out_batch = out + batch_idx * hidden_size;

    for (int hid = 0; hid < hidden_size; ++hid) {
        float z_val = b_ih[hid];
        float r_val = b_ih[hidden_size + hid];
        float n_val = b_ih[2 * hidden_size + hid];

        for (int k = 0; k < in_size; ++k) {
            float x_k = x_batch[k];
            z_val += W_ih[hid * in_size + k] * x_k;
            r_val += W_ih[(hidden_size + hid) * in_size + k] * x_k;
            n_val += W_ih[(2 * hidden_size + hid) * in_size + k] * x_k;
        }

        for (int j = 0; j < hidden_size; ++j) {
            float h_j = h_batch[j];
            z_val += W_hh[hid * hidden_size + j] * h_j;
            r_val += W_hh[(hidden_size + hid) * hidden_size + j] * h_j;
            n_val += W_hh[(2 * hidden_size + hid) * hidden_size + j] * h_j;
        }

        float z = 1.0f / (1.0f + expf(-z_val));
        float r = 1.0f / (1.0f + expf(-r_val));
        float n = tanhf(n_val);

        out_batch[hid] = (1.0f - z) * n + z * h_batch[hid];
    }
}

torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor b_ih, torch::Tensor W_hh, torch::Tensor b_hh) {
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int in_size = x.size(2);
    int hidden_size = h0.size(2);
    int num_layers = h0.size(0);

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::Tensor h_n = torch::zeros({num_layers, batch_size, hidden_size}, options);
    h_n.copy_(h0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    for (int layer = 0; layer < num_layers; ++layer) {
        torch::Tensor h = h_n[layer].clone();
        torch::Tensor h_next = torch::zeros({batch_size, hidden_size}, options);

        for (int t = 0; t < seq_len; ++t) {
            gru_step_kernel<<<num_blocks, block_size, 0, stream>>>(
                x[t].data_ptr<float>(),
                h.data_ptr<float>(),
                W_ih[layer].data_ptr<float>(),
                b_ih[layer].data_ptr<float>(),
                W_hh[layer].data_ptr<float>(),
                b_hh[layer].data_ptr<float>(),
                h_next.data_ptr<float>(),
                batch_size, in_size, hidden_size
            );
            cudaStreamSynchronize(stream);
            h.copy_(h_next);
        }
        h_n[layer].copy_(h);
    }

    cudaStreamDestroy(stream);
    return h_n;
}
"""

gru_cpp_source = "torch::Tensor gru_forward_cuda(torch::Tensor x, torch::Tensor h0, torch::Tensor W_ih, torch::Tensor b_ih, torch::Tensor W_hh, torch::Tensor b_hh);"

gru_custom_ops = load_inline(
    name="gru_custom_ops",
    cpp_sources=gru_cpp_source,
    cuda_sources=gru_cuda_source,
    functions=["gru_forward_cuda"],
    verbose=False,
    extra_cflags=["-O3", "-std=c++17"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first

        self.weight_ih = nn.Parameter(torch.empty(num_layers, 3 * hidden_size, input_size))
        self.bias_ih = nn.Parameter(torch.zeros(num_layers, 3 * hidden_size)) if bias else None
        self.weight_hh = nn.Parameter(torch.empty(num_layers, 3 * hidden_size, hidden_size))
        self.bias_hh = nn.Parameter(torch.zeros(num_layers, 3 * hidden_size)) if bias else None

        self._init_weights()

    def _init_weights(self):
        for layer in range(self.num_layers):
            nn.init.orthogonal_(self.weight_hh[layer])
            nn.init.uniform_(self.weight_ih[layer], -1.0 / (self.input_size ** 0.5), 1.0 / (self.input_size ** 0.5))
            if self.bias:
                nn.init.zeros_(self.bias_ih[layer])
                nn.init.zeros_(self.bias_hh[layer])
                self.bias_hh[layer, self.hidden_size:2*self.hidden_size] = 1.0

    def forward(self, x, h0):
        if self.bias_ih is None:
            b_ih = torch.zeros_like(self.weight_ih)
            b_hh = torch.zeros_like(self.weight_hh)
        else:
            b_ih = self.bias_ih
            b_hh = self.bias_hh
        return gru_custom_ops.gru_forward_cuda(x, h0, self.weight_ih, b_ih, self.weight_hh, b_hh)