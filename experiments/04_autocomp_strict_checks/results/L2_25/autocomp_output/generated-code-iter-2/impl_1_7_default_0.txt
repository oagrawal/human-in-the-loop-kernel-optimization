import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for channel-wise minimum reduction
cuda_sources = r"""
__global__ void channel_min_kernel(const float* __restrict__ x, float* __restrict__ out,
                                   int B, int C, int H, int W) {
    int total_hw = H * W;
    int total_bw = B * total_hw;
    
    // Grid-stride loop to handle all (batch, height, width) elements
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_bw; idx += blockDim.x * gridDim.x) {
        int b = idx / total_hw;
        int hw = idx % total_hw;
        int h = hw / W;
        int w = hw % W;

        // Initialize with the first channel value
        float min_val = x[b * C * total_hw + h * W + w];
        int base_idx = b * C * total_hw + h * W + w;
        int channel_stride = H * W;
        
        // Unrolled loop over channels for optimal register usage
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c * channel_stride];
            if (val < min_val) min_val = val;
        }
        out[idx] = min_val;
    }
}
"""

# C++ wrapper for PyTorch extension loading
cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor channel_min(torch::Tensor x) {
    AT_ASSERTM(x.is_cuda(), "x must be a CUDA tensor");
    AT_ASSERTM(x.dim() == 4, "x must be a 4D tensor");
    
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape matches torch.min(..., dim=1, keepdim=True)[0]
    auto out = torch::empty({B, 1, H, W}, x.options());
    
    int threads = 512;
    int blocks = (B * H * W + threads - 1) / threads;
    channel_min_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W);
    
    return out;
}
"""

# Load the inline extension (compiles once, cached by name)
_channel_min_ext = load_inline(
    name='channel_min_custom',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['channel_min'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)


class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, applies a custom CUDA minimum operation, 
    and applies Tanh twice.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace generic torch.min with highly optimized inline CUDA kernel
        x = _channel_min_ext.channel_min(x)
        x = torch.tanh(x)
        x = torch.tanh(x)
        return x
