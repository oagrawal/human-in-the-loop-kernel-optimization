import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x;
    int total_spatial = N * H * W;

    if (idx >= total_spatial) return;

    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    extern __shared__ float sdata[];
    int tid = threadIdx.x;

    // Each thread loads one channel value into shared memory
    float val = 1e38f;
    if (tid < C) {
        int base_idx = n * C * H * W + h * W + w;
        val = x[base_idx + tid * (H * W)];
    }
    sdata[tid] = val;
    __syncthreads();

    // Perform reduction in shared memory
    float min_val = sdata[0];
    #pragma unroll
    for (int c = 1; c < C; ++c) {
        if (sdata[c] < min_val) min_val = sdata[c];
    }

    // Apply double tanh
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty({N, 1, H, W}, x.options());

    // Launch one block per spatial location (n, h, w)
    // Each block has C threads, one per channel
    int blocks = N * H * W;
    int threads = C;
    size_t shared_mem_size = C * sizeof(float);

    fused_min_tanh_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W
    );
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
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
