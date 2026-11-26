import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <pybind11/pybind11.h>

struct GeluGraphState;

GeluGraphState* gelu_graph_create(torch::Tensor x, torch::Tensor y);
void gelu_graph_replay(GeluGraphState* state, torch::Tensor x, torch::Tensor y);
void gelu_graph_destroy(GeluGraphState* state);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;

    m.def("graph_create", [](torch::Tensor x, torch::Tensor y) {
        GeluGraphState* state = gelu_graph_create(x, y);
        return py::capsule(state, "GeluGraphState", [](PyObject* capsule) {
            auto* ptr = static_cast<GeluGraphState*>(
                PyCapsule_GetPointer(capsule, "GeluGraphState"));
            if (ptr) {
                gelu_graph_destroy(ptr);
            } else {
                PyErr_Clear();
            }
        });
    });

    m.def("graph_replay", [](py::capsule capsule, torch::Tensor x, torch::Tensor y) {
        auto* state = static_cast<GeluGraphState*>(
            PyCapsule_GetPointer(capsule.ptr(), "GeluGraphState"));
        if (!state) {
            throw std::runtime_error("Invalid GELU graph capsule");
        }
        gelu_graph_replay(state, x, y);
    });
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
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

struct GeluGraphState {
    int device;
    int64_t n;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaGraphNode_t kernel_node;
};

static void check_tensor_pair(torch::Tensor x, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(y.scalar_type() == at::kFloat, "y must be float32");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(),
                "x and y must be contiguous");
    TORCH_CHECK(x.numel() == y.numel(), "x and y must have the same number of elements");
}

static void set_graph_pointers(
    GeluGraphState* state,
    torch::Tensor x,
    torch::Tensor y
) {
    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t n = state->n;

    cudaKernelNodeParams params{};
    C10_CUDA_CHECK(cudaGraphKernelNodeGetParams(state->kernel_node, &params));

    void* kernel_args[] = {&x_ptr, &y_ptr, &n};
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(
        cudaGraphExecKernelNodeSetParams(state->exec, state->kernel_node, &params));
}

GeluGraphState* gelu_graph_create(torch::Tensor x, torch::Tensor y) {
    check_tensor_pair(x, y);
    c10::cuda::CUDAGuard device_guard(x.device());

    auto* state = new GeluGraphState{};
    state->device = x.get_device();
    state->n = x.numel();

    const int threads = 256;
    const int blocks = static_cast<int>((state->n + threads * 4 - 1) / (threads * 4));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gelu_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), state->n);

    cudaError_t end_status = cudaStreamEndCapture(stream, &state->graph);
    if (end_status != cudaSuccess) {
        delete state;
        C10_CUDA_CHECK(end_status);
    }

    C10_CUDA_CHECK(cudaGraphInstantiate(&state->exec, state->graph, 0));

    size_t node_count = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(state->graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    C10_CUDA_CHECK(cudaGraphGetNodes(state->graph, nodes.data(), &node_count));

    state->kernel_node = nullptr;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            state->kernel_node = node;
            break;
        }
    }
    TORCH_CHECK(state->kernel_node != nullptr, "Captured GELU kernel node not found");

    set_graph_pointers(state, x, y);
    return state;
}

void gelu_graph_replay(GeluGraphState* state, torch::Tensor x, torch::Tensor y) {
    TORCH_CHECK(state != nullptr, "Invalid GELU graph state");
    check_tensor_pair(x, y);
    TORCH_CHECK(x.get_device() == state->device, "Input is on the wrong device");
    TORCH_CHECK(x.numel() == state->n, "Input has the wrong number of elements");

    c10::cuda::CUDAGuard device_guard(x.device());
    set_graph_pointers(state, x, y);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaGraphLaunch(state->exec, stream));
}

void gelu_graph_destroy(GeluGraphState* state) {
    if (!state) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(state->device);
    if (state->exec) {
        cudaGraphExecDestroy(state->exec);
    }
    if (state->graph) {
        cudaGraphDestroy(state->graph);
    }
    delete state;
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
        self._graphs = {}

    def forward(self, x):
        if not x.is_cuda:
            raise ValueError("x must be a CUDA tensor")
        if x.dtype != torch.float32:
            raise ValueError("x must be float32")
        if not x.is_contiguous():
            raise ValueError("x must be contiguous")

        y = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return y

        key = (x.device.index, n)
        graph = self._graphs.get(key)
        if graph is None:
            graph = self._gelu.graph_create(x, y)
            self._graphs[key] = graph

        self._gelu.graph_replay(graph, x, y)
        return y
