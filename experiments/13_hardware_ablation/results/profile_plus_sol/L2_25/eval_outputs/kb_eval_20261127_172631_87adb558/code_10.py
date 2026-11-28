import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_cuda(torch::Tensor x);

torch::Tensor fused_min_tanh(torch::Tensor x) {
    return fused_min_tanh_cuda(x);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void min_tanh_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int channels,
    int spatial)
{
    constexpr int ITEMS_PER_THREAD = 4;
    const int tid = threadIdx.x;
    const int s0 = blockIdx.x * (blockDim.x * ITEMS_PER_THREAD) + tid;
    const int batch_base = blockIdx.y * channels * spatial;
    const int out_base = blockIdx.y * spatial;

    #pragma unroll
    for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
        const int s = s0 + item * blockDim.x;
        if (s < spatial) {
            float m = x[batch_base + s];
            for (int c = 1; c < channels; ++c) {
                m = fminf(m, x[batch_base + c * spatial + s]);
            }
            out[out_base + s] = tanhf(tanhf(m));
        }
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int spatial = h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    const int blocks_x =
        (spatial + threads * 4 - 1) / (threads * 4);

    min_tanh_kernel<<<
        dim3(blocks_x, n),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()
    >>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="fused_min_tanh_ops",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return _fused_ops.fused_min_tanh(x)
