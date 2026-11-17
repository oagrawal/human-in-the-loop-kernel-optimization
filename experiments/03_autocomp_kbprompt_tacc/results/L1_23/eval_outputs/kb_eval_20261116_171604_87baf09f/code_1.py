import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <float.h>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* row_ptr = x + row * D;
    float* out_row_ptr = out + row * D;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    extern __shared__ float shared_mem[];
    float* s_max = shared_mem;
    float* s_sum = shared_mem + num_threads;

    // Initialize shared memory for reduction
    s_max[tid] = -FLT_MAX;
    s_sum[tid] = 0.0f;
    __syncthreads();

    // Pass 1: Thread-local max and scaled sum
    float local_max = -FLT_MAX;
    float local_sum = 0.0f;

    for (int i = tid; i < D; i += num_threads) {
        float val = row_ptr[i];
        if (val > local_max) {
            local_sum *= expf(local_max - val);
            local_max = val;
            local_sum = 1.0f;
        } else {
            local_sum += expf(val - local_max);
        }
    }

    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    __syncthreads();

    // Block-wide reduction for max and sum
    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_max = s_max[tid + stride];
            float other_sum = s_sum[tid + stride];
            if (other_max > s_max[tid]) {
                s_sum[tid] *= expf(s_max[tid] - other_max);
                s_max[tid] = other_max;
                s_sum[tid] += other_sum;
            } else {
                s_sum[tid] += other_sum * expf(other_max - s_max[tid]);
            }
        }
        __syncthreads();
    }

    // Broadcast global max and sum to all threads
    float global_max = s_max[0];
    float global_sum = s_sum[0];
    __syncthreads();

    // Pass 2: Compute final softmax values
    for (int i = tid; i < D; i += num_threads) {
        out_row_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
    }
}
"""

cpp_source = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// CUDA kernel declaration
void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int D);

// C++ wrapper to launch the kernel
torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out) {
    int N = x.size(0);
    int D = x.size(1);
    int block = 1024;
    int grid = N;
    size_t shared_mem = 2 * block * sizeof(float);
    
    softmax_kernel<<<grid, block, shared_mem>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, D);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &softmax_cuda, "Softmax forward (CUDA)", py::arg("x"), py::arg("out"));
}
"""

# Compile and load the inline CUDA extension
softmax_ext = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["forward"],
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3'],
    verbose=True
)

class ModelNew(nn.Module):
    """
    Optimized model that applies Softmax activation using a custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        if not x.is_contiguous():
            x = x.contiguous()
        out = torch.empty_like(x)
        softmax_ext.forward(x, out)
        return out

def get_inputs():
    batch_size = 4096
    dim = 393216
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []
