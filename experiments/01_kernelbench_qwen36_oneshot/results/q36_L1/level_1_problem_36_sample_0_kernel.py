import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

rms_norm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda.h>

template <typename scalar_t>
__global__ void rms_norm_kernel(const scalar_t* x, scalar_t* out, int num_features, float eps, int num_samples) {
    int idx = blockIdx.x;
    if (idx >= num_samples) return;

    int tid = threadIdx.x;
    int total_threads = blockDim.x;
    
    extern __shared__ float sdata[];
    
    float sum = 0.0f;
    for (int i = tid; i < num_features; i += total_threads) {
        float val = (float)x[idx * num_features + i];
        sum += val * val;
    }
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = total_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float rms_inv = rsqrtf(sdata[0] / num_features + eps);
        sdata[0] = rms_inv;
    }
    __syncthreads();
    
    float rms_inv = sdata[0];
    for (int i = tid; i < num_features; i += total_threads) {
        out[idx * num_features + i] = (scalar_t)((float)x[idx * num_features + i] * rms_inv);
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor x, int num_features, float eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    auto orig_shape = x.sizes();
    x = x.view({-1, num_features}).contiguous();
    auto out = torch::empty_like(x);
    
    int num_samples = x.size(0);
    const int block_size = 128;
    const int grid_size = num_samples;
    size_t shared_mem_size = block_size * sizeof(float);
    
    rms_norm_kernel<float><<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), num_features, eps, num_samples
    );
    cudaDeviceSynchronize();
    
    out = out.view(orig_shape);
    return out;
}
"""

rms_norm_cpp_source = "torch::Tensor rms_norm_cuda(torch::Tensor x, int num_features, float eps);"

rms_norm = load_inline(
    name="rms_norm",
    cpp_sources=rms_norm_cpp_source,
    cuda_sources=rms_norm_source,
    functions=["rms_norm_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Simple model that performs RMS Normalization using a custom fused CUDA kernel.
    """
    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        """
        Initializes the RMSNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            eps (float, optional): A small value added to the denominator to avoid division by zero. Defaults to 1e-5.
        """
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies RMS Normalization to the input tensor using a custom CUDA kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with RMS Normalization applied, same shape as input.
        """
        return rms_norm.rms_norm_cuda(x, self.num_features, self.eps)