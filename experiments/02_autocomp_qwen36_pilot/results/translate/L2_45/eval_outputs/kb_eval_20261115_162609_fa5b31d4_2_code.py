import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void logsumexp_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* row_ptr = input + row * cols;
    
    // Shared memory for reduction: stores max in [0, blockSize), sum in [blockSize, 2*blockSize)
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    float local_max = -1e30f;
    float local_sum = 0.0f;

    // Each thread processes cols / blockDim.x elements (1024 / 256 = 4)
    for (int i = tid; i < cols; i += blockDim.x) {
        float val = row_ptr[i];
        if (val > local_max) {
            local_sum = expf(val - local_max) + local_sum;
            local_max = val;
        } else if (val < local_max) {
            local_sum += expf(val - local_max);
        }
    }
    
    sdata[tid] = local_max;
    sdata[tid + blockDim.x] = local_sum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_max = sdata[tid + stride];
            float other_sum = sdata[tid + stride + blockDim.x];
            if (other_max > sdata[tid]) {
                sdata[tid + blockDim.x] = expf(sdata[tid] - other_max) * sdata[tid + blockDim.x] + other_sum;
                sdata[tid] = other_max;
            } else {
                sdata[tid + blockDim.x] += expf(other_max - sdata[tid]) * sdata[tid + blockDim.x];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[row] = logf(sdata[blockDim.x]) + sdata[0];
    }
}

torch::Tensor logsumexp_custom(torch::Tensor input) {
    int rows = input.size(0);
    int cols = input.size(1);
    auto output = torch::empty({rows}, input.options());
    
    int blockSize = 256;
    int gridSize = rows;
    size_t sharedMemSize = 2 * blockSize * sizeof(float);
    
    logsumexp_kernel<<<gridSize, blockSize, sharedMemSize, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), rows, cols
    );
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("logsumexp_custom", &logsumexp_custom, "Custom LogSumExp");
}
"""

cpp_source = ""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=["-O2"],
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        # Replaced torch.logsumexp with custom inline CUDA kernel
        x = custom_ops.logsumexp_custom(x)
        return x

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]
