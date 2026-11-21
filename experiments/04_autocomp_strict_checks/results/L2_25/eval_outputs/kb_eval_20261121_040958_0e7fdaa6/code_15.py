import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_chunks = N * H * (W / 4);

    if (idx < total_chunks) {
        int n = idx / (H * (W / 4));
        int rem = idx - n * (H * (W / 4));
        int h = rem / (W / 4);
        int w_chunk = rem - h * (W / 4);

        int base_w = w_chunk * 4;
        int channel_stride = H * W;
        int n_offset = n * C * H * W;
        int h_offset = h * W;

        float min0 = 1e38f, min1 = 1e38f, min2 = 1e38f, min3 = 1e38f;

        // Cast to float4 pointer for vectorized access
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        int offset = n_offset + h_offset + base_w;

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float4 v = x4[offset + c * (channel_stride / 4)];
            
            if (v.x < min0) min0 = v.x;
            if (v.y < min1) min1 = v.y;
            if (v.z < min2) min2 = v.z;
            if (v.w < min3) min3 = v.w;
        }

        out[n * H * W + h * W + base_w + 0] = tanhf(tanhf(min0));
        out[n * H * W + h * W + base_w + 1] = tanhf(tanhf(min1));
        out[n * H * W + h * W + base_w + 2] = tanhf(tanhf(min2));
        out[n * H * W + h * W + base_w + 3] = tanhf(tanhf(min3));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * (W / 4) + threads - 1) / threads;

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
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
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
