import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void depthwise_conv2d_kernel(const float* input, const float* weight, float* output, 
                                        int batch_size, int channels, int height, int width,
                                        int out_height, int out_width,
                                        int kernel_size, int stride, int padding, 
                                        const float* bias, bool has_bias) {
    int bz = blockIdx.z;
    int by = blockIdx.y;
    int bx = blockIdx.x;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int c = bz % channels;
    int b = bz / channels;
    
    int x = bx * blockDim.x + tx;
    int y = by * blockDim.y + ty;
    
    if (x >= out_width || y >= out_height) return;
    
    extern __shared__ float s_weights[];
    int w_offset = c * kernel_size * kernel_size;
    int idx = tx + ty * blockDim.x;
    if (idx < kernel_size * kernel_size) {
        s_weights[idx] = weight[w_offset + idx];
    }
    __syncthreads();
    
    int y_in = y * stride - padding;
    int x_in = x * stride - padding;
    
    long long input_stride_c = (long long)height * width;
    long long input_stride_b = (long long)channels * input_stride_c;
    
    long long base_input_idx = (long long)b * input_stride_b + (long long)c * input_stride_c;
    const float* base_input = input + base_input_idx;
    
    float sum = 0.0f;
    
    for (int ky = 0; ky < kernel_size; ++ky) {
        int iy = y_in + ky;
        if (iy < 0 || iy >= height) continue;
        
        int row_offset = iy * width;
        
        for (int kx = 0; kx < kernel_size; ++kx) {
            int ix = x_in + kx;
            if (ix < 0 || ix >= width) continue;
            
            sum += base_input[row_offset + ix] * s_weights[ky * kernel_size + kx];
        }
    }
    
    if (has_bias) {
        sum += bias[c];
    }
    
    long long out_stride_c = (long long)out_height * out_width;
    long long out_stride_b = (long long)channels * out_stride_c;
    
    long long base_output_idx = (long long)b * out_stride_b + (long long)c * out_stride_c;
    output[base_output_idx + y * out_width + x] = sum;
}

torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding) {
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    
    auto kernel_size = weight.size(2);
    
    auto out_height = (height + 2 * padding - kernel_size) / stride + 1;
    auto out_width = (width + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, channels, out_height, out_width}, input.options());
    
    dim3 block(16, 16);
    dim3 grid((out_width + 15) / 16, (out_height + 15) / 16, batch_size * channels);
    
    bool has_bias = bias.numel() > 0;
    
    size_t shared_mem_size = kernel_size * kernel_size * sizeof(float);
    
    depthwise_conv2d_kernel<<<grid, block, shared_mem_size>>>(
        input.data_ptr<float>(), 
        weight.data_ptr<float>(), 
        output.data_ptr<float>(),
        batch_size, channels, height, width,
        out_height, out_width,
        kernel_size, stride, padding,
        bias.data_ptr<float>(), 
        has_bias
    );
    
    return output;
}
"""

cpp_source = """
#include <torch/extension.h>
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

module = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
    extra_cflags=[''],
    extra_ldflags=[''],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        conv = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.weight = conv.weight
        self.bias = conv.bias if bias else None
        self.stride = stride
        self.padding = padding
        self.depthwise_conv2d = module.depthwise_conv2d_cuda

    def forward(self, x):
        bias_tensor = self.bias if self.bias is not None else torch.empty(0, device=x.device)
        return self.depthwise_conv2d(x, self.weight, bias_tensor, self.stride, self.padding)