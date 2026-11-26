import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Fused tanh-approximate GELU with CUDA Graph replay");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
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

    bool operator<(const GraphKey& other) const {
        if (device != other.device) {
            return device < other.device;
        }
        return shape < other.shape;
    }
};

struct GraphState {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
};

static std::map<GraphKey, GraphState> graph_cache;
static std::mutex graph_cache_mutex;

static GraphState capture_gelu_graph(
    const float* x,
    float* y,
    int64_t n,
    cudaStream_t stream
) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));

    C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gelu_kernel<<<blocks, threads, 0, stream>>>(x, y, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    GraphState state;
    C10_CUDA_CHECK(cudaStreamEndCapture(stream, &state.graph));

    size_t node_count = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(state.graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count > 0) {
        C10_CUDA_CHECK(cudaGraphGetNodes(state.graph, nodes.data(), &node_count));
    }

    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            state.kernel_node = node;
            break;
        }
    }

    TORCH_CHECK(state.kernel_node != nullptr, "Failed to find GELU kernel node");
    C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&state.executable, state.graph, 0));
    return state;
}

static void update_and_replay(
    GraphState& state,
    const float* x,
    float* y,
    int64_t n,
    cudaStream_t stream
) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));

    const float* x_arg = x;
    float* y_arg = y;
    int64_t n_arg = n;
    void* kernel_args[] = {&x_arg, &y_arg, &n_arg};

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_kernel);
    params.gridDim = dim3(blocks, 1, 1);
    params.blockDim = dim3(threads, 1, 1);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(
        cudaGraphExecKernelNodeSetParams(state.executable, state.kernel_node, &params)
    );
    C10_CUDA_CHECK(cudaGraphLaunch(state.executable, stream));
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

    const int device = x.get_device();
    const GraphKey key{device, x.sizes().vec()};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    std::lock_guard<std::mutex> lock(graph_cache_mutex);
    auto it = graph_cache.find(key);
    if (it == graph_cache.end()) {
        GraphState state = capture_gelu_graph(
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            n,
            stream
        );
        it = graph_cache.emplace(key, state).first;
    }

    update_and_replay(
        it->second,
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        n,
        stream
    );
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
