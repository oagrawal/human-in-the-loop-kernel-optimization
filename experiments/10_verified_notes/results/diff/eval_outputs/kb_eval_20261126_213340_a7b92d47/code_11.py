import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nchw(torch::Tensor y, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_nchw", &fused_min_tanh_nchw);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_tanh_nchw_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t channels,
    int64_t spatial,
    int64_t blocks_per_image)
{
    const int64_t n = static_cast<int64_t>(blockIdx.x) / blocks_per_image;
    const int64_t s =
        (static_cast<int64_t>(blockIdx.x) % blocks_per_image) * blockDim.x
        + threadIdx.x;

    if (s >= spatial) {
        return;
    }

    const int64_t base = n * channels * spatial + s;
    float v = CUDART_INF_F;

    // Threads in a warp visit consecutive spatial positions, so each channel
    // plane is read coalescently.
    for (int64_t c = 0; c < channels; ++c) {
        v = fminf(v, y[base + c * spatial] + bias[c]);
    }

    out[n * spatial + s] = tanhf(tanhf(v));
}

torch::Tensor fused_min_tanh_nchw(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(y.device() == bias.device(), "inputs must be on the same device");
    TORCH_CHECK(
        y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(y.dim() == 4 && bias.dim() == 1, "expected 4D y and 1D bias");
    TORCH_CHECK(y.is_contiguous(), "convolution output must be contiguous NCHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int64_t n = y.size(0);
    const int64_t channels = y.size(1);
    const int64_t h = y.size(2);
    const int64_t w = y.size(3);
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int64_t spatial = h * w;
    auto out = torch::empty({n, 1, h, w}, y.options());

    if (n == 0 || spatial == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int64_t blocks_per_image = (spatial + threads - 1) / threads;
    const int64_t blocks = n * blocks_per_image;

    min_tanh_nchw_kernel<<<
        static_cast<unsigned int>(blocks),
        threads,
        0,
        at::cuda::getCurrentCUDAStream().stream()>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial,
        blocks_per_image);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_nchw_min_tanh",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        # Keep convolution input, weights, and output in contiguous NCHW layout.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._postprocess = _get_extension()

    def forward(self, x):
        x = x.contiguous()
        y = self.conv._conv_forward(x, self.conv.weight, None)
        return self._postprocess.fused_min_tanh_nchw(y, self.conv.bias)
