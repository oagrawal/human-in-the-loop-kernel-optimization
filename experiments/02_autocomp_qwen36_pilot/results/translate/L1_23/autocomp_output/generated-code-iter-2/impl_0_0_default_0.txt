import torch
import torch.nn as nn
import torch.utils.cpp_extension

CUDA_SOURCE = r"""
__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* in_row = input + (int64_t)row * D;
    float* out_row = output + (int64_t)row * D;
    int tid = threadIdx.x;
    int tid_max = blockDim.x;

    // Pass 1: Find max value in the row using grid-stride loop
    float max_val = -1e30f;
    for (int i = tid; i < D; i += tid_max) {
        if (in_row[i] > max_val) max_val = in_row[i];
    }
    __shared__ float s_max[256];
    s_max[tid] = max_val;
    __syncthreads();

    for (int s = tid_max / 2; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    max_val = s_max[0];

    // Pass 2: Compute exp and row sum
    float sum = 0.0f;
    for (int i = tid; i < D; i += tid_max) {
        float val = expf(in_row[i] - max_val);
        out_row[i] = val;
        sum += val;
    }
    __shared__ float s_sum[256];
    s_sum[tid] = sum;
    __syncthreads();

    for (int s = tid_max / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    sum = s_sum[0];

    // Pass 3: Normalize
    for (int i = tid; i < D; i += tid_max) {
        out_row[i] /= sum;
    }
}
"""

CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D);

at::Tensor softmax_cuda_forward(at::Tensor x) {
    CHECK_INPUT(x);
    auto output = torch::empty_like(x);
    int N = x.size(0);
    int D = x.size(1);
    int threads = 256;
    int blocks = N;

    softmax_kernel<<<blocks, threads>>>(x.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &softmax_cuda_forward, "Softmax forward (Custom CUDA)");
}
"""

# Compile and load the custom extension inline
softmax_ops = torch.utils.cpp_extension.load_inline(
    name="softmax_custom_ops",
    cpp_sources=CPP_SOURCE,
    cuda_sources=CUDA_SOURCE,
    extra_cflags=["-std=c++17", "-O2"],
    extra_cuda_cflags=["-O2", "-arch=sm_80"],
    is_python_module=True
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return softmax_ops.forward(x)
