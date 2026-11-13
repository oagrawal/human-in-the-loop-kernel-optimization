import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

softmax_sigmoid_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits>

__global__ void softmax_sigmoid_kernel(const float* x, float* out, int num_slices, int channels, int stride_c) {
    int slice_idx = blockIdx.x;
    if (slice_idx >= num_slices) return;
    
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    
    __shared__ float sdata[64];
    __shared__ float s_max[1];
    __shared__ float s_sum[1];
    
    float local_max = -std::numeric_limits<float>::infinity();
    
    // Load data into shared memory
    for (int i = tid; i < channels; i += block_size) {
        float val = x[slice_idx * stride_c + i];
        sdata[i] = val;
        if (val > local_max) local_max = val;
    }
    // Handle cases where channels < block_size
    for (int i = channels + tid; i < block_size; i += block_size) {
        sdata[i] = -std::numeric_limits<float>::infinity();
    }
    __syncthreads();
    
    // Parallel reduction for max
    for (int offset = block_size / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            if (sdata[tid] > sdata[tid + offset]) {
                sdata[tid] = sdata[tid + offset];
            }
        }
        __syncthreads();
    }
    if (tid == 0) s_max[0] = sdata[0];
    __syncthreads();
    
    float max_val = s_max[0];
    
    // Parallel reduction for sum of exponentials
    float local_sum_val = 0.0f;
    for (int i = tid; i < channels; i += block_size) {
        local_sum_val += expf(sdata[i] - max_val);
    }
    sdata[tid] = local_sum_val;
    // Initialize unused lanes to 0
    for (int i = channels + tid; i < block_size; i += block_size) {
        sdata[i] = 0.0f;
    }
    __syncthreads();
    
    for (int offset = block_size / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) s_sum[0] = sdata[0];
    __syncthreads();
    
    float sum_exp = s_sum[0];
    float inv_sum_exp = 1.0f / sum_exp;
    
    // Compute softmax and sigmoid
    for (int i = tid; i < channels; i += block_size) {
        float softmax_val = expf(sdata[i] - max_val) * inv_sum_exp;
        float sigmoid_val = 1.0f / (1.0f + expf(-softmax_val));
        out[slice_idx * stride_c + i] = sigmoid_val;
    }
}

torch::Tensor softmax_sigmoid_forward_cuda(torch::Tensor x) {
    auto num_slices = x.size(0) * x.size(2) * x.size(3) * x.size(4);
    auto channels = x.size(1);
    auto stride_c = x.stride(1);
    
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(channels <= 64, "Channels must be <= 64 for this kernel");
    
    auto out = torch::zeros_like(x);
    
    const int block_size = 64;
    const int num_blocks = num_slices;
    
    softmax_sigmoid_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), num_slices, channels, stride_c);
    
    return out;
}
"""

softmax_sigmoid_cpp_source = (
    "torch::Tensor softmax_sigmoid_forward_cuda(torch::Tensor x);"
)

softmax_sigmoid = load_inline(
    name="softmax_sigmoid",
    cpp_sources=softmax_sigmoid_cpp_source,
    cuda_sources=softmax_sigmoid_cuda_source,
    functions=["softmax_sigmoid_forward_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.op = softmax_sigmoid.softmax_sigmoid_forward_cuda

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.op(x)
        return x