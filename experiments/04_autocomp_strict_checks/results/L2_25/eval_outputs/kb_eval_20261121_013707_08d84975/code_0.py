import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int N, int C_in, int C_out, int H, int W, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = N * HW;

    if (idx < total) {
        int n = idx / HW;
        int rem = idx % HW;
        int h = rem / W;
        int w_idx = rem % W;

        float min_val = FLT_MAX;

        // Compute convolution and track minimum across output channels
        for (int co = 0; co < C_out; ++co) {
            float sum = 0.0f;
            
            // Spatial loop over kernel
            #pragma unroll
            for (int ky = 0; ky < K; ++ky) {
                int h_in = h + ky;
                if (h_in >= H) continue;
                
                #pragma unroll
                for (int kx = 0; kx < K; ++kx) {
                    int w_in = w_idx + kx;
                    if (w_in >= W) continue;

                    // Channel loop
                    for (int ci = 0; ci < C_in; ++ci) {
                        sum += x[n * C_in * HW + ci * HW + h_in * W + w_in] *
                               w[co * C_in * K * K + ci * K * K + ky * K + kx];
                    }
                }
            }
            sum += b[co];
            if (sum < min_val) min_val = sum;
        }

        // Apply tanh twice
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, int C_in, int C_out, int K) {
    auto N = x.size(0);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W)
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    fused_conv_min_tanh_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
        out.data_ptr<float>(), N, C_in, C_out, H, W, K);
        
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, int C_in, int C_out, int K);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh_forward", &fused_conv_min_tanh_forward, 
          "Fused Conv2d, Min across channels, and double tanh (CUDA)");
}
"""

# Compile and load the custom extension
_custom_ops = load_inline(
    name='fused_conv_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '-arch=sm_80'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses Conv2d, channel-wise minimum, and double tanh 
    into a single high-performance CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Keep Conv2d layer to properly allocate and store learnable parameters
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x):
        # Directly call the fused CUDA kernel, bypassing PyTorch's Conv2d implementation
        # and eliminating intermediate tensor allocations.
        return _custom_ops.fused_conv_min_tanh_forward(
            x.contiguous(), 
            self.conv.weight.contiguous(), 
            self.conv.bias.contiguous(),
            self.conv.in_channels, 
            self.conv.out_channels, 
            self.conv.kernel_size[0]
        )
