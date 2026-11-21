import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int HW = H * W;
    int total_NHW = N * HW;
    
    // Tile size determined by C to maximize occupancy while keeping shared memory usage low
    int TILE = (C <= 16) ? 64 : 16;
    __shared__ float sdata[64][64];
    
    int elem = blockIdx.x * TILE + threadIdx.x;
    
    // Each thread loads C values for its assigned NHW element into shared memory
    if (elem < total_NHW) {
        int n = elem / HW;
        int rem = elem % HW;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            sdata[threadIdx.x][c] = x[n * C * HW + c * HW + rem];
        }
    }
    __syncthreads();
    
    // Reduction across channels using cached shared memory
    if (elem < total_NHW) {
        float min_val = sdata[threadIdx.x][0];
        #pragma unroll
        for (int c = 1; c < C; ++c) {
            float val = sdata[threadIdx.x][c];
            if (val < min_val) min_val = val;
        }
        out[elem] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int TILE = (C <= 16) ? 64 : 16;
    int total_NHW = N * H * W;
    int blocks = (total_NHW + TILE - 1) / TILE;
    
    fused_min_tanh_nchw_kernel<<<blocks, TILE>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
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
