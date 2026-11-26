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
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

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

struct GraphKey {
    int device;
    std::vector<int64_t> sizes;

    bool operator<(const GraphKey& other) const {
        if (device != other.device) {
            return device < other.device;
        }
        return sizes < other.sizes;
    }
};

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    int blocks = 0;
    int64_t n_vec4 = 0;
};

static std::map<GraphKey, std::unique_ptr<GraphEntry>>& graph_cache() {
    static std::map<GraphKey, std::unique_ptr<GraphEntry>> cache;
    return cache;
}

static std::mutex& graph_cache_mutex() {
    static std::mutex mutex;
    return mutex;
}

static void create_graph_entry(
    GraphEntry& entry,
    const torch::Tensor& x,
    torch::Tensor& y,
    cudaStream_t stream)
{
    constexpr int threads = 256;
    entry.n_vec4 = x.numel() / 4;
    entry.blocks = static_cast<int>(
        std::min<int64_t>(8192, (entry.n_vec4 + threads - 1) / threads));

    C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    gelu_vec4_kernel<<<entry.blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()),
        reinterpret_cast<float4*>(y.data_ptr<float>()),
        entry.n_vec4);
    C10_CUDA_CHECK(cudaStreamEndCapture(stream, &entry.graph));

    size_t num_nodes = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nullptr, &num_nodes));
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nodes.data(), &num_nodes));

    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            entry.kernel_node = node;
            break;
        }
    }
    TORCH_CHECK(entry.kernel_node != nullptr, "Captured graph has no kernel node");

#if CUDART_VERSION >= 12000
    C10_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, 0));
#else
    C10_CUDA_CHECK(cudaGraphInstantiate(
        &entry.exec, entry.graph, nullptr, nullptr, 0));
#endif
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

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    GraphKey key{x.get_device(), x.sizes().vec()};

    // Serialize graph parameter updates and launches for this shared cache.
    std::lock_guard<std::mutex> lock(graph_cache_mutex());
    auto& cache = graph_cache();
    auto it = cache.find(key);
    if (it == cache.end()) {
        auto entry = std::make_unique<GraphEntry>();
        create_graph_entry(*entry, x, y, stream);
        it = cache.emplace(std::move(key), std::move(entry)).first;
    }

    GraphEntry& entry = *it->second;

    // Update the captured kernel's pointers so each replay uses the current
    // input and newly allocated output tensor.
    const float4* input_ptr =
        reinterpret_cast<const float4*>(x.data_ptr<float>());
    float4* output_ptr = reinterpret_cast<float4*>(y.data_ptr<float>());
    int64_t count = entry.n_vec4;
    void* kernel_args[] = {&input_ptr, &output_ptr, &count};

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vec4_kernel);
    params.gridDim = dim3(entry.blocks, 1, 1);
    params.blockDim = dim3(256, 1, 1);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        entry.exec, entry.kernel_node, &params));
    C10_CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));

    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cuda_module = load_inline(
            name="gelu_vec4_cuda_graph_inline",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=None,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )

    def forward(self, x):
        return self._cuda_module.forward(x)
