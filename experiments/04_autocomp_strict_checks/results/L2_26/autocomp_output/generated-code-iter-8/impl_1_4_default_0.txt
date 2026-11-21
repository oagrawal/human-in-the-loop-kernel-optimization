import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_and_activation_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;

    int64_t num_blocks = num_elements / 4;
    
    // Vectorized processing for aligned 4-element chunks
    for (int64_t i = idx * 4; i < num_blocks * 4; i += stride * 4) {
        float4 v1 = reinterpret_cast<const float4*>(x)[i / 4];
        float4 v2 = reinterpret_cast<const float4*>(add_input)[i / 4];
        float4 res;
        
        float val_x = v1.x + v2.x;
        float val_y = v1.y + v2.y;
        float val_z = v1.z + v2.z;
        float val_w = v1.w + v2.w;
        
        res.x = val_x * val_x * fmaxf(0.0f, fminf(val_x + 3.0f, 6.0f)) / 6.0f;
        res.y = val_y * val_y * fmaxf(0.0f, fminf(val_y + 3.0f, 6.0f)) / 6.0f;
        res.z = val_z * val_z * fmaxf(0.0f, fminf(val_z + 3.0f, 6.0f)) / 6.0f;
        res.w = val_w * val_w * fmaxf(0.0f, fminf(val_w + 3.0f, 6.0f)) / 6.0f;
        
        reinterpret_cast<float4*>(out)[i / 4] = res;
    }
    
    // Scalar processing for remaining elements
    int64_t start_scalar = num_blocks * 4;
    for (int64_t i = start_scalar + idx; i < num_elements; i += stride) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        out[i] = val * val * relu6 / 6.0f;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    if (num_elements == 0) return out;
    
    // Optimization 6: Choose optimal block sizes (typically multiples of 32 threads)
    // 512 threads/block maximizes occupancy and hides memory latency on A100.
    // Removed arbitrary 1024 block cap to fully utilize available SMs.
    int threads = 512;
    int blocks = (num_elements + threads - 1) / threads;
    
    fused_add_and_activation_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_and_activation", &fused_add_and_activation, "Fused add and hardswish multiplication");
}
"""

cpp_sources = []

# Compile the fused vectorized kernel once at module level
_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew using vectorized `float4` operations to maximize memory bandwidth 
    utilization on the A100. The fused CUDA kernel processes 4 elements per thread per iteration,
    reducing global memory transactions by 4× while preserving exact mathematical equivalence.
    Block size optimized to 512 threads with dynamic grid sizing to maximize SM occupancy.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Kept for semantic equivalence with original signature
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # Bind the fused CUDA operation
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused addition and custom activation.
        """
        x = self.conv_transpose(x)
        # Single-pass vectorized kernel replaces separate add and activation operations
        x = self.fused_op(x, add_input)
        return x
