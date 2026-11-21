import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int hw = H * W;
    int total = N * hw;

    for (int i = idx; i < total; i += stride) {
        int n = i / hw;
        int rem = i % hw;
        int h = rem / W;
        int w = rem % W;

        int base = n * C * hw + h * W + w;
        int ch_stride = hw;

        float min_val;
        // Vectorized spatial load when W is a multiple of 4
        if (W % 4 == 0) {
            float4 v = reinterpret_cast<const float4*>(x + base)[0];
            min_val = v.x;
            if (v.y < min_val) min_val = v.y;
            if (v.z < min_val) min_val = v.z;
            if (v.w < min_val) min_val = v.w;
        } else {
            min_val = x[base];
            #pragma unroll
            for (int k = 1; k < W; ++k) {
                if (x[base + k] < min_val) min_val = x[base + k];
            }
        }

        // Channel minimization loop
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            int ch_base = base + c * ch_stride;
            float val;
            if (W % 4 == 0) {
                float4 v = reinterpret_cast<const float4*>(x + ch_base)[0];
                val = v.x;
                if (v.y < val) val = v.y;
                if (v.z < val) val = v.z;
                if (v.w < val) val = v.w;
            } else {
                val = x[ch_base];
                #pragma unroll
                for (int k = 1; k < W; ++k) {
                    if (x[ch_base + k] < val) val = x[ch_base + k];
                }
            }
            if (val < min_val) min_val = val;
        }

        out[i] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    blocks = (blocks > 65535) ? 65535 : blocks;

    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

_custom_ops = load_inline(
    name='fused_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a fused minimum operation, 
    Tanh, and another Tanh using custom CUDA code with vectorized memory accesses.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = _custom_ops.fused_min_tanh_forward(x)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
