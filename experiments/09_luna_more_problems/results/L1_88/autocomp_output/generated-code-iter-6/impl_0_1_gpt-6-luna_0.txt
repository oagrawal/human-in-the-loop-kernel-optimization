import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


gelu_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float gelu_one(float v) {
    const float x3 = v * v * v;
    const float t = tanhf(0.7978845608028654f * (v + 0.044715f * x3));
    return (0.5f * v) * (1.0f + t);
}

__global__ void gelu_vectorized_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t base =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (base >= n) {
        return;
    }

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) |
          reinterpret_cast<uintptr_t>(y)) & 0xF) == 0;

    if (aligned && base + 3 < n) {
        const float4 a = reinterpret_cast<const float4*>(x)[base / 4];
        float4 b;
        b.x = gelu_one(a.x);
        b.y = gelu_one(a.y);
        b.z = gelu_one(a.z);
        b.w = gelu_one(a.w);
        reinterpret_cast<float4*>(y)[base / 4] = b;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t idx = base + k;
            if (idx < n) {
                y[idx] = gelu_one(x[idx]);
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

    constexpr int threads = 256;
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    if (n > 0) {
        gelu_vectorized_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n
        );
    }
    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_cuda_graph",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._graph = None
        self._graph_key = None
        self._captured_input = None
        self._graph_output = None

    def forward(self, x):
        if not x.is_cuda:
            raise ValueError("x must be a CUDA tensor")
        if x.dtype != torch.float32:
            raise ValueError("x must be float32")
        if not x.is_contiguous():
            raise ValueError("x must be contiguous")

        key = (x.device, x.data_ptr(), tuple(x.shape), x.dtype)

        if key != self._graph_key:
            # Warm up the extension before capture and wait for its launches.
            gelu_extension.gelu_cuda(x)
            gelu_extension.gelu_cuda(x)
            torch.cuda.current_stream(x.device).synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = gelu_extension.gelu_cuda(x)

            graph.replay()

            self._graph = graph
            self._graph_key = key
            self._captured_input = x
            self._graph_output = graph_output
        else:
            self._graph.replay()

        return self._graph_output
