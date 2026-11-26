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
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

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

struct GraphSlot {
    cudaGraphExec_t exec = nullptr;
    cudaEvent_t done = nullptr;
    bool has_launch = false;
};

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    std::vector<GraphSlot> slots;
};

static std::mutex graph_mutex;
static std::map<std::pair<int, int64_t>, GraphEntry> graph_cache;

static void add_graph_slot(GraphEntry& entry) {
    GraphSlot slot;
    C10_CUDA_CHECK(cudaGraphInstantiate(
        &slot.exec, entry.graph, nullptr, nullptr, 0));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(
        &slot.done, cudaEventDisableTiming));
    entry.slots.push_back(slot);
}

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
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto key = std::make_pair(x.get_device(), n);

    std::lock_guard<std::mutex> lock(graph_mutex);
    auto it = graph_cache.find(key);

    if (it == graph_cache.end()) {
        C10_CUDA_CHECK(cudaStreamBeginCapture(
            stream, cudaStreamCaptureModeThreadLocal));

        gelu_vectorized_kernel<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n);

        cudaGraph_t graph = nullptr;
        C10_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

        GraphEntry entry;
        entry.graph = graph;

        size_t node_count = 0;
        C10_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
        std::vector<cudaGraphNode_t> nodes(node_count);
        C10_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel) {
                entry.kernel_node = node;
                break;
            }
        }
        TORCH_CHECK(entry.kernel_node != nullptr, "GELU graph has no kernel node");

        add_graph_slot(entry);
        it = graph_cache.emplace(key, std::move(entry)).first;
    }

    GraphEntry& entry = it->second;
    GraphSlot* selected = nullptr;

    for (auto& slot : entry.slots) {
        if (!slot.has_launch) {
            selected = &slot;
            break;
        }

        cudaError_t status = cudaEventQuery(slot.done);
        if (status == cudaSuccess) {
            selected = &slot;
            break;
        }
        if (status != cudaErrorNotReady) {
            C10_CUDA_CHECK(status);
        }
    }

    // Keep separate executable instances when earlier replays are still in flight.
    if (selected == nullptr) {
        add_graph_slot(entry);
        selected = &entry.slots.back();
    }

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t kernel_n = n;
    void* kernel_args[] = {&x_ptr, &y_ptr, &kernel_n};

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vectorized_kernel);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        selected->exec, entry.kernel_node, &params));
    C10_CUDA_CHECK(cudaGraphLaunch(selected->exec, stream));
    C10_CUDA_CHECK(cudaEventRecord(selected->done, stream));
    selected->has_launch = true;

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

    def forward(self, x):
        return gelu_extension.gelu_cuda(x)
