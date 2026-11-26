import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Fused tanh-approximate GELU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float alpha = 0.7978845608028654f;
    constexpr float beta = 0.044715f;
    const float x3 = (x * x) * x;
    const float inner = alpha * (x + beta * x3);
    return (0.5f * x) * (1.0f + __tanhf(inner));
}

__global__ void gelu_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(x + i);
        float4 r;
        r.x = gelu_value(v.x);
        r.y = gelu_value(v.y);
        r.z = gelu_value(v.z);
        r.w = gelu_value(v.w);
        *reinterpret_cast<float4*>(y + i) = r;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (i + k < n) {
                y[i + k] = gelu_value(x[i + k]);
            }
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n > 0) {
        constexpr int threads = 512;
        const int blocks =
            static_cast<int>((n + threads * 4 - 1) / (threads * 4));
        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y;
}
"""

_GELU_EXTENSION = None


def _get_gelu_extension():
    global _GELU_EXTENSION
    if _GELU_EXTENSION is None:
        _GELU_EXTENSION = load_inline(
            name="fused_tanh_gelu_cuda_graph_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _GELU_EXTENSION


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._gelu = _get_gelu_extension()
        self._graph = None
        self._graph_key = None
        self._graph_input = None
        self._graph_output = None

    def _capture(self, x, key):
        current = torch.cuda.current_stream(x.device)
        warmup = torch.cuda.Stream(device=x.device)
        warmup.wait_stream(current)

        with torch.cuda.stream(warmup):
            self._gelu.gelu(x)

        current.wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(x.device):
            with torch.cuda.graph(graph, stream=current):
                output = self._gelu.gelu(x)

        self._graph = graph
        self._graph_key = key
        # The graph refers to this input address, so keep its storage alive.
        self._graph_input = x
        self._graph_output = output

    def forward(self, x):
        key = (
            x.device,
            x.dtype,
            tuple(x.shape),
            tuple(x.stride()),
            x.data_ptr(),
        )

        if self._graph is None or key != self._graph_key:
            self._capture(x, key)

        self._graph.replay()
        return self._graph_output
