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

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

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

namespace {

constexpr int kThreads = 256;
constexpr int kGraphSlots = 32;

struct GraphSlot {
    cudaGraphExec_t exec = nullptr;
    cudaEvent_t done = nullptr;
    bool has_launched = false;
};

struct GraphState {
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    std::array<GraphSlot, kGraphSlots> slots;
    size_t next_slot = 0;
};

std::mutex graph_mutex;
std::map<std::pair<int, int64_t>, std::unique_ptr<GraphState>> graph_cache;

std::unique_ptr<GraphState> create_graph_state(
    const float* x,
    float* y,
    int64_t n,
    cudaStream_t stream
) {
    const int blocks = static_cast<int>(
        (n + static_cast<int64_t>(kThreads) * 4 - 1) /
        (static_cast<int64_t>(kThreads) * 4)
    );

    // Warm up the kernel before capture, including any lazy module loading.
    gelu_kernel<<<blocks, kThreads, 0, stream>>>(x, y, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));

    C10_CUDA_CHECK(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
    );
    gelu_kernel<<<blocks, kThreads, 0, stream>>>(x, y, n);
    C10_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    auto state = std::make_unique<GraphState>();
    state->graph = graph;

    size_t node_count = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    C10_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            state->kernel_node = node;
            break;
        }
    }
    TORCH_CHECK(state->kernel_node != nullptr, "Captured GELU kernel node not found");

    for (auto& slot : state->slots) {
        C10_CUDA_CHECK(
            cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0)
        );
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
    }

    return state;
}

} // namespace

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

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int device = x.get_device();
    const auto key = std::make_pair(device, n);

    std::lock_guard<std::mutex> lock(graph_mutex);
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
        auto state = create_graph_state(
            x.data_ptr<float>(), y.data_ptr<float>(), n, stream
        );
        it = graph_cache.emplace(key, std::move(state)).first;
    }

    GraphState& state = *it->second;
    GraphSlot& slot = state.slots[state.next_slot];
    state.next_slot = (state.next_slot + 1) % kGraphSlots;

    // Do not modify a graph executable while an earlier launch of it is running.
    if (slot.has_launched) {
        const cudaError_t status = cudaEventQuery(slot.done);
        if (status == cudaErrorNotReady) {
            C10_CUDA_CHECK(cudaEventSynchronize(slot.done));
        } else {
            C10_CUDA_CHECK(status);
        }
    }

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t count = n;
    void* kernel_args[] = {&x_ptr, &y_ptr, &count};

    const int blocks = static_cast<int>(
        (n + static_cast<int64_t>(kThreads) * 4 - 1) /
        (static_cast<int64_t>(kThreads) * 4)
    );
    cudaKernelNodeParams params{};
    params.func = (void*)gelu_kernel;
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(kThreads);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(
        cudaGraphExecKernelNodeSetParams(slot.exec, state.kernel_node, &params)
    );
    C10_CUDA_CHECK(cudaGraphLaunch(slot.exec, stream));
    C10_CUDA_CHECK(cudaEventRecord(slot.done, stream));
    slot.has_launched = true;

    return y;
}
"""

_GELU_EXTENSION = None


def _get_gelu_extension():
    global _GELU_EXTENSION
    if _GELU_EXTENSION is None:
        _GELU_EXTENSION = load_inline(
            name="fused_tanh_gelu_graph_ext",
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
