import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gelu_forward, "Fused vectorized GELU forward");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff = 0.044715f;

    const float x3 = (x * x) * x;
    const float z = kSqrtTwoOverPi * (x + kCubicCoeff * x3);
    return 0.5f * x * (1.0f + __tanhf(z));
}

__global__ void gelu_vec4_kernel(
    const float4* __restrict__ input,
    float4* __restrict__ output,
    int64_t n_vec4)
{
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec4;
         i += stride) {
        const float4 v = input[i];
        float4 r;
        r.x = gelu_value(v.x);
        r.y = gelu_value(v.y);
        r.z = gelu_value(v.z);
        r.w = gelu_value(v.w);
        output[i] = r;
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.numel() % 4 == 0,
                "input element count must be divisible by four");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);

    const int64_t n_vec4 = x.numel() / 4;
    if (n_vec4 == 0) {
        return y;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>(8192, (n_vec4 + threads - 1) / threads));

    gelu_vec4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()),
        reinterpret_cast<float4*>(y.data_ptr<float>()),
        n_vec4);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cuda_module = load_inline(
            name="gelu_vec4_inline_tanh_graph",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=None,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
        # Retain each input so its address remains valid for the graph.
        self._graph_cache = {}

    def forward(self, x):
        if not x.is_cuda:
            raise RuntimeError("input must be a CUDA tensor")
        if x.dtype != torch.float32:
            raise RuntimeError("input must be float32")
        if not x.is_contiguous():
            raise RuntimeError("input must be contiguous")
        if x.numel() % 4 != 0:
            raise RuntimeError("input element count must be divisible by four")
        if x.numel() == 0:
            return torch.empty_like(x)

        key = (
            x.device.index,
            x.data_ptr(),
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
        )

        cached = self._graph_cache.get(key)
        if cached is not None:
            graph, output, _retained_input = cached
            graph.replay()
            return output

        # Warm up the kernel outside capture.
        current = torch.cuda.current_stream(device=x.device)
        warmup = torch.cuda.Stream(device=x.device)
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup):
            self._cuda_module.forward(x)
            self._cuda_module.forward(x)
        current.wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=current):
            output = self._cuda_module.forward(x)

        graph.replay()
        self._graph_cache[key] = (graph, output, x)
        return output
