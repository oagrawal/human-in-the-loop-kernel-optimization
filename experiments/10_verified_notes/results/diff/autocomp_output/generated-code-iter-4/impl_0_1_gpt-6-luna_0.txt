import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh", &fused_min_tanh);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int plane,
    int total)
{
    const bool vectorized = (plane & 3) == 0;

    if (!vectorized) {
        const int p = blockIdx.x * blockDim.x + threadIdx.x;
        if (p >= total) return;

        const int n = p / plane;
        const int s = p - n * plane;
        const int batch_offset = n * channels * plane;

        float v = x[batch_offset + s] + bias[0];
        for (int c = 1; c < channels; ++c) {
            const float t = x[batch_offset + c * plane + s] + bias[c];
            v = fminf(v, t);
        }
        out[p] = tanhf(tanhf(v));
        return;
    }

    const int p = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (p >= total) return;

    if (p + 3 < total) {
        const int n = p / plane;
        const int s = p - n * plane;
        const int batch_offset = n * channels * plane;

        const float4* x0 = reinterpret_cast<const float4*>(
            x + batch_offset + s);
        float4 v = *x0;
        const float b0 = bias[0];
        v.x += b0;
        v.y += b0;
        v.z += b0;
        v.w += b0;

        for (int c = 1; c < channels; ++c) {
            const float4 t = *reinterpret_cast<const float4*>(
                x + batch_offset + c * plane + s);
            const float bc = bias[c];
            v.x = fminf(v.x, t.x + bc);
            v.y = fminf(v.y, t.y + bc);
            v.z = fminf(v.z, t.z + bc);
            v.w = fminf(v.w, t.w + bc);
        }

        v.x = tanhf(tanhf(v.x));
        v.y = tanhf(tanhf(v.y));
        v.z = tanhf(tanhf(v.z));
        v.w = tanhf(tanhf(v.w));
        *reinterpret_cast<float4*>(out + p) = v;
    } else {
        // Scalar handling for a possible final partial group.
        for (int k = 0; k < 4; ++k) {
            const int q = p + k;
            if (q >= total) break;

            const int n = q / plane;
            const int s = q - n * plane;
            const int batch_offset = n * channels * plane;

            float v = x[batch_offset + s] + bias[0];
            for (int c = 1; c < channels; ++c) {
                const float t = x[batch_offset + c * plane + s] + bias[c];
                v = fminf(v, t);
            }
            out[q] = tanhf(tanhf(v));
        }
    }
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int plane = h * w;
    const int total = n * plane;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    const bool vectorized = (plane & 3) == 0;
    const int work_items = vectorized ? (total + 3) / 4 : total;
    const int blocks = (work_items + threads - 1) / threads;

    min_tanh_kernel<<<blocks, threads, 0,
                      at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        plane,
        total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_tf32_fused_postprocess_vectorized",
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._postprocess = _get_extension()

    def forward(self, x):
        y = self.conv._conv_forward(x, self.conv.weight, None)
        return self._postprocess.fused_min_tanh(y, self.conv.bias)
