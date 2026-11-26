import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_graph_cuda(torch::Tensor x, torch::Tensor y);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu_graph", &gelu_graph_cuda, "CUDA-Graph tanh-approximate GELU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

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

struct GraphKey {
    int device;
    std::vector<int64_t> shape;

    bool operator==(const GraphKey& other) const {
        return device == other.device && shape == other.shape;
    }
};

struct GraphKeyHash {
    size_t operator()(const GraphKey& key) const {
        size_t h = std::hash<int>{}(key.device);
        for (const auto dim : key.shape) {
            h ^= std::hash<int64_t>{}(dim) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct GraphEntry {
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
};

static std::unordered_map<GraphKey, GraphEntry, GraphKeyHash> graph_cache;
static std::mutex graph_cache_mutex;

torch::Tensor gelu_graph_cuda(torch::Tensor x, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat,
                "x and y must be float32");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(),
                "x and y must be contiguous");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have the same shape");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same device");

    const int64_t n = x.numel();
    if (n == 0) {
        return y;
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    const int device = x.get_device();
    const GraphKey key{device, x.sizes().vec()};

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));
    const dim3 grid(blocks);
    const dim3 block(threads);

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t n_arg = n;
    void* kernel_args[] = {&x_ptr, &y_ptr, &n_arg};

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_kernel);
    params.gridDim = grid;
    params.blockDim = block;
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    // Serialize updates to a cached executable, then enqueue its replay on the
    // caller's current stream.
    std::lock_guard<std::mutex> lock(graph_cache_mutex);
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
        cudaGraph_t graph = nullptr;
        GraphEntry entry;

        C10_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        C10_CUDA_CHECK(cudaGraphAddKernelNode(
            &entry.kernel_node, graph, nullptr, 0, &params));
        C10_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, graph, 0));
        C10_CUDA_CHECK(cudaGraphDestroy(graph));

        it = graph_cache.emplace(key, entry).first;
    }

    C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        it->second.exec, it->second.kernel_node, &params));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device);
    C10_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    return y;
}
"""

_GELU_GRAPH_EXTENSION = None


def _get_gelu_graph_extension():
    global _GELU_GRAPH_EXTENSION
    if _GELU_GRAPH_EXTENSION is None:
        _GELU_GRAPH_EXTENSION = load_inline(
            name="gelu_cuda_graph_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _GELU_GRAPH_EXTENSION


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._gelu = _get_gelu_graph_extension()

    def forward(self, x):
        y = torch.empty_like(x)
        return self._gelu.gelu_graph(x, y)
