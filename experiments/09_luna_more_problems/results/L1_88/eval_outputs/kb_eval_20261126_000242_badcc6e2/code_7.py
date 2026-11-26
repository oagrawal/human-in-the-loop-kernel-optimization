import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Tanh-approximate GELU using a CUDA graph");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>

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

struct GeluGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t node = nullptr;
};

static std::mutex graph_mutex;
static std::unordered_map<int, GeluGraph> graphs_by_device;

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n == 0) {
        return y;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t n_arg = n;

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_kernel);
    params.gridDim = dim3(blocks, 1, 1);
    params.blockDim = dim3(threads, 1, 1);
    params.sharedMemBytes = 0;
    void* kernel_args[] = {&x_ptr, &y_ptr, &n_arg};
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    std::lock_guard<std::mutex> lock(graph_mutex);
    GeluGraph& cached = graphs_by_device[x.get_device()];

    if (cached.exec == nullptr) {
        C10_CUDA_CHECK(cudaGraphCreate(&cached.graph, 0));
        C10_CUDA_CHECK(
            cudaGraphAddKernelNode(&cached.node, cached.graph, nullptr, 0, &params)
        );
        C10_CUDA_CHECK(
            cudaGraphInstantiate(&cached.exec, cached.graph, nullptr, nullptr, 0)
        );
    } else {
        C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(cached.exec, cached.node, &params));
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
    C10_CUDA_CHECK(cudaGraphLaunch(cached.exec, stream));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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

    def forward(self, x):
        return self._gelu.gelu(x)
