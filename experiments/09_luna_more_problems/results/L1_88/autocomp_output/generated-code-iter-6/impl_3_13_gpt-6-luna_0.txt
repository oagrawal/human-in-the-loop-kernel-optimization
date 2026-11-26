import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gelu_forward, "GELU forward using a replayed CUDA Graph");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <map>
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
    cudaGraphExec_t executable = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    cudaKernelNodeParams node_params{};
};

static std::map<GraphKey, GraphEntry> graph_cache;
static std::mutex graph_cache_mutex;

static GraphEntry create_graph(
    const float* input,
    float* output,
    int64_t n_vec4,
    cudaStream_t stream)
{
    GraphEntry entry;

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>(8192, (n_vec4 + threads - 1) / threads));

    C10_CUDA_CHECK(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    gelu_vec4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(input),
        reinterpret_cast<float4*>(output),
        n_vec4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    C10_CUDA_CHECK(cudaStreamEndCapture(stream, &entry.graph));

    size_t node_count = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count != 0) {
        C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nodes.data(), &node_count));
    }

    bool found_kernel = false;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType node_type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &node_type));
        if (node_type == cudaGraphNodeTypeKernel) {
            entry.kernel_node = node;
            found_kernel = true;
            break;
        }
    }
    TORCH_CHECK(found_kernel, "Captured CUDA Graph has no kernel node");

    C10_CUDA_CHECK(
        cudaGraphKernelNodeGetParams(entry.kernel_node, &entry.node_params));
    C10_CUDA_CHECK(cudaGraphInstantiate(&entry.executable, entry.graph, 0));

    return entry;
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(
        x.numel() % 4 == 0,
        "input element count must be divisible by four");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);

    const int64_t n_vec4 = x.numel() / 4;
    if (n_vec4 == 0) {
        return y;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    GraphKey key{x.get_device(), x.sizes().vec()};

    std::lock_guard<std::mutex> lock(graph_cache_mutex);
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
        GraphEntry entry = create_graph(
            x.data_ptr<float>(), y.data_ptr<float>(), n_vec4, stream);
        it = graph_cache.emplace(std::move(key), entry).first;
    }

    const float4* input_ptr =
        reinterpret_cast<const float4*>(x.data_ptr<float>());
    float4* output_ptr = reinterpret_cast<float4*>(y.data_ptr<float>());
    int64_t count = n_vec4;
    void* kernel_args[] = {&input_ptr, &output_ptr, &count};

    cudaKernelNodeParams params = it->second.node_params;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        it->second.executable, it->second.kernel_node, &params));
    C10_CUDA_CHECK(cudaGraphLaunch(it->second.executable, stream));

    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cuda_module = load_inline(
            name="gelu_vec4_cuda_graph",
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
