import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh", &fused_min_tanh, "Fused bias, channel min, and tanh");
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t spatial,
    int channels)
{
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n = blockIdx.y;

    if (pixel >= spatial) {
        return;
    }

    const int64_t base = n * channels * spatial + pixel;

    // Accumulate four independent channel minima to reduce the serial
    // dependency chain.
    float m0 = CUDART_INF_F;
    float m1 = CUDART_INF_F;
    float m2 = CUDART_INF_F;
    float m3 = CUDART_INF_F;

    int c = 0;
    for (; c + 3 < channels; c += 4) {
        const int64_t off0 = base + static_cast<int64_t>(c) * spatial;
        const int64_t off1 = off0 + spatial;
        const int64_t off2 = off1 + spatial;
        const int64_t off3 = off2 + spatial;

        m0 = fminf(m0, x[off0] + bias[c]);
        m1 = fminf(m1, x[off1] + bias[c + 1]);
        m2 = fminf(m2, x[off2] + bias[c + 2]);
        m3 = fminf(m3, x[off3] + bias[c + 3]);
    }

    // Fold any channels not included in a group of four into m0.
    for (; c < channels; ++c) {
        const float value =
            x[base + static_cast<int64_t>(c) * spatial] + bias[c];
        m0 = fminf(m0, value);
    }

    float v = fminf(fminf(m0, m1), fminf(m2, m3));
    v = __tanhf(v);
    v = __tanhf(v);
    out[n * spatial + pixel] = v;
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "Expected float32 input");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "Expected float32 bias");
    TORCH_CHECK(x.is_contiguous(), "Convolution output must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t spatial = h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial + threads - 1) / threads),
        static_cast<unsigned int>(n));

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        spatial,
        channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cuda_ops = load_inline(
    name="fused_min_tanh_unrolled_extension",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _cuda_ops.fused_min_tanh(conv, self.conv.bias)
