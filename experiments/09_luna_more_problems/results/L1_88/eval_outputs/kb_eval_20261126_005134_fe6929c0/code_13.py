import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Streaming-cache tanh-approximate GELU");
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

__device__ __forceinline__ float load_cg(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];"
                 : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store_cs(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;"
                 :: "l"(p), "f"(v) : "memory");
}

__global__ void gelu_kernel(const float* __restrict__ x,
                            float* __restrict__ y,
                            int64_t n) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (i + 3 < n) {
        float4 v;
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(x + i));

        const float4 r = make_float4(
            gelu_value(v.x), gelu_value(v.y),
            gelu_value(v.z), gelu_value(v.w));

        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                     ::
                     "l"(y + i),
                     "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w)
                     : "memory");
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (i + k < n) {
                store_cs(y + i + k, gelu_value(load_cg(x + i + k)));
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
        constexpr int threads = 256;
        const int blocks =
            static_cast<int>((n + threads * 4 - 1) / (threads * 4));
        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y;
}
"""

_GELU_EXTENSION = load_inline(
    name="fused_tanh_gelu_graph_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._gelu = _GELU_EXTENSION
        self._graphs = {}

    def forward(self, x):
        # Each graph is bound to the input address it captured. Retaining x
        # prevents that address from being recycled while the graph is cached.
        key = (
            x.device.index,
            x.data_ptr(),
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
        )

        with torch.cuda.device(x.device):
            entry = self._graphs.get(key)

            if entry is None:
                current_stream = torch.cuda.current_stream(x.device)
                warmup_stream = torch.cuda.Stream(device=x.device)
                warmup_stream.wait_stream(current_stream)

                with torch.cuda.stream(warmup_stream):
                    warmup_output = self._gelu.gelu(x)

                current_stream.wait_stream(warmup_stream)
                del warmup_output

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    y = self._gelu.gelu(x)

                entry = (graph, y, x)
                self._graphs[key] = entry

            graph, y, _x_ref = entry
            graph.replay()
            return y
