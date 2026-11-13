import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernels for fused BatchNorm and SubMean
fused_bn_sub_mean_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

#define BLOCK_SIZE 256
#define EPS 1e-5

// Kernel to compute the sum of normalized values for each (batch, channel)
__global__ void compute_mean_sum_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* means_sum,
    int batch_size,
    int channels,
    int spatial_size,
    int x_stride0, int x_stride1, int x_stride2, int x_stride3, int x_stride4,
    int means_stride0, int means_stride1
) {
    int n = blockIdx.x / channels;
    int c = blockIdx.x % channels;
    
    __shared__ float sdata[BLOCK_SIZE];
    
    float sum_val = 0.0f;
    
    // Loop over spatial dimensions with stride
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < spatial_size; i += blockDim.x * gridDim.x) {
        // Calculate linear index for x
        // x is NCHW: [n, c, d, h, w]
        // spatial index i corresponds to d, h, w
        // We can compute d, h, w from i, or just use a linear offset
        // Since we are iterating over spatial dims for fixed n, c, we can use a linear offset
        int offset = n * x_stride0 + c * x_stride1 + i;
        float val = x[offset];
        
        // Apply BatchNorm affine transform
        float r_mean = running_mean[c];
        float r_var = running_var[c];
        float w = weight[c];
        float b = bias[c];
        
        float normalized = (val - r_mean) / sqrt(r_var + EPS);
        float transformed = normalized * w + b;
        
        sum_val += transformed;
    }
    
    // Parallel reduction in shared memory
    sdata[threadIdx.x] = sum_val;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    // Thread 0 writes the sum to global memory
    if (threadIdx.x == 0) {
        means_sum[n * means_stride0 + c * means_stride1] = sum_val;
    }
}

// Kernel to apply BatchNorm and subtract mean
__global__ void apply_bn_sub_mean_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* means,
    float* out,
    int batch_size,
    int channels,
    int spatial_size,
    int x_stride0, int x_stride1, int x_stride2, int x_stride3, int x_stride4,
    int out_stride0, int out_stride1, int out_stride2, int out_stride3, int out_stride4,
    int means_stride0, int means_stride1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * spatial_size;
    
    if (idx < total_elements) {
        int n = idx / (channels * spatial_size);
        int rem = idx % (channels * spatial_size);
        int c = rem / spatial_size;
        int spatial_idx = rem % spatial_size;
        
        int x_offset = n * x_stride0 + c * x_stride1 + spatial_idx;
        int out_offset = n * out_stride0 + c * out_stride1 + spatial_idx;
        
        float val = x[x_offset];
        float r_mean = running_mean[c];
        float r_var = running_var[c];
        float w = weight[c];
        float b = bias[c];
        
        float normalized = (val - r_mean) / sqrt(r_var + EPS);
        float transformed = normalized * w + b;
        
        float mean_val = means[n * means_stride0 + c * means_stride1] / spatial_size;
        
        out[out_offset] = transformed - mean_val;
    }
}

torch::Tensor fused_bn_sub_mean_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var
) {
    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto spatial_size = x.numel() / (batch_size * channels);
    
    auto options = x.options();
    auto means_sum = torch::zeros({batch_size, channels}, options);
    auto out = torch::empty_like(x);
    
    const int block_size = BLOCK_SIZE;
    const int grid_size = batch_size * channels;
    
    // Compute sum of normalized values
    compute_mean_sum_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        means_sum.data_ptr<float>(),
        batch_size,
        channels,
        spatial_size,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4),
        means_sum.stride(0), means_sum.stride(1)
    );
    
    // Apply BatchNorm and subtract mean
    apply_bn_sub_mean_kernel<<<(x.numel() + block_size - 1) / block_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        means_sum.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        channels,
        spatial_size,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3), out.stride(4),
        means_sum.stride(0), means_sum.stride(1)
    );
    
    return out;
}
"""

fused_bn_sub_mean_cpp_source = (
    "torch::Tensor fused_bn_sub_mean_cuda("
    "torch::Tensor x, "
    "torch::Tensor weight, "
    "torch::Tensor bias, "
    "torch::Tensor running_mean, "
    "torch::Tensor running_var"
    ");"
)

# Compile the inline CUDA code
fused_bn_sub_mean = load_inline(
    name="fused_bn_sub_mean",
    cpp_sources=fused_bn_sub_mean_cpp_source,
    cuda_sources=fused_bn_sub_mean_source,
    functions=["fused_bn_sub_mean_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class FusedBatchNormSubMean(nn.Module):
    """
    Custom module that fuses BatchNorm3d and spatial mean subtraction.
    """
    def __init__(self, num_features, eps=1e-5):
        super(FusedBatchNormSubMean, self).__init__()
        self.num_features = num_features
        self.eps = eps
        
        # Initialize parameters to match PyTorch BatchNorm defaults
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        # x is expected to be [N, C, D, H, W]
        # fused_bn_sub_mean_cuda expects x, weight, bias, running_mean, running_var
        return fused_bn_sub_mean.fused_bn_sub_mean_cuda(
            x, self.weight, self.bias, self.running_mean, self.running_var
        )


class ModelNew(nn.Module):
    """
    A 3D convolutional transpose layer followed by Fused Batch Normalization and subtraction.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.fused_bn = FusedBatchNormSubMean(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.fused_bn(x)
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    batch_size = 16
    in_channels = 16
    depth, height, width = 16, 32, 32
    return [torch.rand(batch_size, in_channels, depth, height, width).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    in_channels = 16
    out_channels = 32
    kernel_size = 3
    stride = 2
    padding = 1
    return [in_channels, out_channels, kernel_size, stride, padding]