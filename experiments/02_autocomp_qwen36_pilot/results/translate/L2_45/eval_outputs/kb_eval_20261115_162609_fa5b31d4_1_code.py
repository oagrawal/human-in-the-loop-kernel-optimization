import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cpp_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

void logsumexp_wrapper(torch::Tensor x, torch::Tensor y, int batch_size, int feat_dim);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("logsumexp_wrapper", &logsumexp_wrapper, "LogSumExp wrapper");
}
"""

cuda_sources = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void logsumexp_kernel(const float* x, float* y, int batch_size, int feat_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        const float* row = x + idx * feat_dim;
        float max_val = -INFINITY;
        for (int j = 0; j < feat_dim; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }
        float sum_exp = 0.0f;
        for (int j = 0; j < feat_dim; ++j) {
            sum_exp += expf(row[j] - max_val);
        }
        y[idx] = max_val + logf(sum_exp);
    }
}

void logsumexp_wrapper(torch::Tensor x, torch::Tensor y, int batch_size, int feat_dim) {
    int block = 256;
    int grid = (batch_size + block - 1) / block;
    logsumexp_kernel<<<grid, block>>>(x.data_ptr<float>(), y.data_ptr<float>(), batch_size, feat_dim);
}
"""

_logsumexp_module = load_inline(
    name='logsumexp_cuda',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    is_python_module=False,
    extra_cuda_cflags=['-arch=sm_80']
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        
        batch_size = x.size(0)
        feat_dim = x.size(1)
        y = torch.empty(batch_size, dtype=x.dtype, device=x.device)
        _logsumexp_module.logsumexp_wrapper(x, y, batch_size, feat_dim)
        return y
