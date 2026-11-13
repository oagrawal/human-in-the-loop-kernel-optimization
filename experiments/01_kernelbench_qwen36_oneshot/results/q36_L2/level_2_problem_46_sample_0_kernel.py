import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_tanh_sub_pool_kernel(
    const float* __restrict__ conv_out,
    float* __restrict__ out,
    int batch_size,
    int channels,
    int conv_h,
    int conv_w,
    int pool_h,
    int pool_w,
    int stride_h,
    int stride_w,
    float subtract1,
    float subtract2) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int out_h = (conv_h - pool_h) / stride_h + 1;
    int out_w = (conv_w - pool_w) / stride_w + 1;
    int total_out = batch_size * channels * out_h * out_w;
    
    if (idx < total_out) {
        int temp = idx;
        int ow = temp % out_w;
        temp /= out_w;
        int oh = temp % out_h;
        temp /= out_h;
        int c = temp % channels;
        int b = temp / channels;
        
        float sum = 0.0f;
        int window_size = pool_h * pool_w;
        
        for (int ph = 0; ph < pool_h; ++ph) {
            for (int pw = 0; pw < pool_w; ++pw) {
                int ih = oh * stride_h + ph;
                int iw = ow * stride_w + pw;
                float val = conv_out[b * channels * conv_h * conv_w + c * conv_h * conv_w + ih * conv_w + iw];
                val = tanhf(val - subtract1);
                val = val - subtract2;
                sum += val;
            }
        }
        out[idx] = sum / (float)window_size;
    }
}

torch::Tensor fused_tanh_sub_pool_cuda(torch::Tensor conv_out, float subtract1, float subtract2, int pool_h, int pool_w) {
    auto batch_size = conv_out.size(0);
    auto channels = conv_out.size(1);
    auto conv_h = conv_out.size(2);
    auto conv_w = conv_out.size(3);
    
    auto out_h = (conv_h - pool_h) / pool_h + 1;
    auto out_w = (conv_w - pool_w) / pool_w + 1;
    
    auto out = torch::empty({batch_size, channels, out_h, out_w}, conv_out.options());
    
    const int block_size = 256;
    int total_elements = batch_size * channels * out_h * out_w;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_tanh_sub_pool_kernel<<<grid_size, block_size>>>(
        conv_out.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        channels,
        conv_h,
        conv_w,
        pool_h,
        pool_w,
        pool_h,
        pool_w,
        subtract1,
        subtract2
    );
    
    cudaDeviceSynchronize();
    return out;
}
"""

cpp_source = "torch::Tensor fused_tanh_sub_pool_cuda(torch::Tensor conv_out, float subtract1, float subtract2, int pool_h, int pool_w);"

fused_ops = load_inline(
    name="fused_tanh_sub_pool",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_tanh_sub_pool_cuda"],
    verbose=True,
    extra_cflags=["-O2"],
    extra_cuda_cflags=["-O2"],
)


class ModelNew(nn.Module):
    """
    Optimized Model that fuses subtraction, tanh activation, subtraction and average pooling into a single CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.kernel_size_pool = kernel_size_pool

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_tanh_sub_pool_cuda(x, self.subtract1_value, self.subtract2_value, self.kernel_size_pool, self.kernel_size_pool)
        return x