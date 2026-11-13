import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused operations
fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* input, float* output, 
                                 int batch_size, int channels, 
                                 int height, int width, 
                                 int pool_kernel, int pool_stride, 
                                 float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * channels;
    if (idx >= total) return;

    int b = idx / channels;
    int c = idx % channels;
    
    const float* in_ptr = input + (b * channels + c) * height * width;
    
    int h_out = (height - pool_kernel) / pool_stride + 1;
    int w_out = (width - pool_kernel) / pool_stride + 1;
    
    float sum = 0.0f;
    for (int i = 0; i < h_out; ++i) {
        for (int j = 0; j < w_out; ++j) {
            float local_max = -3.402823466e+38F;
            for (int ki = 0; ki < pool_kernel; ++ki) {
                for (int kj = 0; kj < pool_kernel; ++kj) {
                    int h_in = i * pool_stride + ki;
                    int w_in = j * pool_stride + kj;
                    if (h_in < height && w_in < width) {
                        float val = in_ptr[h_in * width + w_in];
                        if (val > local_max) local_max = val;
                    }
                }
            }
            if (local_max > max_val) local_max = max_val;
            if (local_max < min_val) local_max = min_val;
            sum += local_max;
        }
    }
    
    float mean_val = sum / (h_out * w_out);
    float out_val = tanhf(mean_val);
    output[idx] = out_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int batch_size, int channels, 
                             int height, int width, int pool_kernel, int pool_stride,
                             float min_val, float max_val) {
    auto output = torch::zeros({batch_size, channels, 1, 1}, input.options());
    
    int total = batch_size * channels;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, channels, height, width,
        pool_kernel, pool_stride, min_val, max_val
    );
    
    return output;
}
"""

fused_ops_cpp_source = (
    "torch::Tensor fused_ops_cuda(torch::Tensor input, int batch_size, int channels, "
    "int height, int width, int pool_kernel, int pool_stride, float min_val, float max_val);"
)

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool_kernel_size = maxpool_kernel_size
        self.maxpool_stride = maxpool_stride
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        batch_size = x.size(0)
        channels = x.size(1)
        height = x.size(2)
        width = x.size(3)
        
        x = self.fused_ops.fused_ops_cuda(
            x, batch_size, channels, height, width,
            self.maxpool_kernel_size, self.maxpool_stride,
            self.hardtanh_min, self.hardtanh_max
        )
        return x