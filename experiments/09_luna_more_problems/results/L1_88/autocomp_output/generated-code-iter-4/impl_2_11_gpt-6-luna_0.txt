import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gelu_forward, "GELU forward with cached CUDA graph replay");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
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
    int64_t n_vec4;

    bool operator==(const GraphKey& other) const {
        return device == other.device && n_vec4 == other.n_vec4;
    }
};

struct GraphKeyHash {
    size_t operator()(const GraphKey& key) const {
        const size_t h1 = std::hash<int>{}(key.device);
        const size_t h2 = std::hash<int64_t>{}(key.n_vec4);
        return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
    }
};

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
};

static std::mutex g_graph_mutex;
static std::unordered_map<GraphKey, GraphEntry, GraphKeyHash> g_graph_cache;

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

    const GraphKey key{x.get_device(), n_vec4};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    std::lock_guard<std::mutex> lock(g_graph_mutex);
    auto it = g_graph_cache.find(key);

    if (it == g_graph_cache.end()) {
        GraphEntry entry;

        C10_CUDA_CHECK(cudaStreamBeginCapture(
            stream, cudaStreamCaptureModeThreadLocal));

        gelu_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(x.data_ptr<float>()),
            reinterpret_cast<float4*>(y.data_ptr<float>()),
            n_vec4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        C10_CUDA_CHECK(cudaStreamEndCapture(stream, &entry.graph));

        size_t node_count = 0;
        C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nullptr, &node_count));
        std::vector<cudaGraphNode_t> nodes(node_count);
        C10_CUDA_CHECK(cudaGraphGetNodes(
            entry.graph, nodes.data(), &node_count));

        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel) {
                entry.kernel_node = node;
                break;
            }
        }
        TORCH_CHECK(entry.kernel_node != nullptr,
                    "captured GELU graph has no kernel node");

        C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(
            &entry.exec, entry.graph, 0));

        it = g_graph_cache.emplace(key, entry).first;
        C10_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    } else {
        const float4* input_ptr =
            reinterpret_cast<const float4*>(x.data_ptr<float>());
        float4* output_ptr =
            reinterpret_cast<float4*>(y.data_ptr<float>());
        int64_t count = n_vec4;
        void* kernel_params[] = {&input_ptr, &output_ptr, &count};

        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(gelu_vec4_kernel);
        params.gridDim = dim3(blocks);
        params.blockDim = dim3(threads);
        params.sharedMemBytes = 0;
        params.kernelParams = kernel_params;
        params.extra = nullptr;

        C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
            it->second.exec, it->second.kernel_node, &params));
        C10_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cuda_module = load_inline(
            name="gelu_vec4_cuda_graph_replay",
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
