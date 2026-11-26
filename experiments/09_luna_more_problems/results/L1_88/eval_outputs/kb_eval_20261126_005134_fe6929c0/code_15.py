import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <pybind11/pybind11.h>

void* gelu_graph_create(torch::Tensor x, torch::Tensor y);
void gelu_graph_replay(void* graph, torch::Tensor x, torch::Tensor y);
void gelu_graph_destroy(void* graph);

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("capture", [](torch::Tensor x, torch::Tensor y) {
        void* graph = gelu_graph_create(x, y);
        return py::capsule(graph, "gelu_graph", [](PyObject* capsule) {
            void* ptr = PyCapsule_GetPointer(capsule, "gelu_graph");
            if (ptr != nullptr) {
                gelu_graph_destroy(ptr);
            } else {
                PyErr_Clear();
            }
        });
    });

    m.def("replay", [](py::capsule graph, torch::Tensor x, torch::Tensor y) {
        gelu_graph_replay(graph.get_pointer("gelu_graph"), x, y);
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

__device__ __forceinline__ float load_cg(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store_cs(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__global__ void gelu_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (i + 3 < n) {
        float4 v;
        asm volatile(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(x + i)
        );

        const float4 r = make_float4(
            gelu_value(v.x), gelu_value(v.y),
            gelu_value(v.z), gelu_value(v.w)
        );

        asm volatile(
            "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(y + i), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w)
            : "memory"
        );
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (i + k < n) {
                store_cs(y + i + k, gelu_value(load_cg(x + i + k)));
            }
        }
    }
}

namespace {
constexpr int kThreads = 256;

struct GeluGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    int64_t n = 0;
    int device = -1;
};

void check_cuda(cudaError_t status, const char* operation) {
    TORCH_CHECK(
        status == cudaSuccess,
        operation, ": ", cudaGetErrorString(status)
    );
}

int gelu_blocks(int64_t n) {
    return static_cast<int>((n + kThreads * 4 - 1) / (kThreads * 4));
}

void set_kernel_params(GeluGraph* state, const float* x, float* y) {
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_kernel);
    params.gridDim = dim3(gelu_blocks(state->n), 1, 1);
    params.blockDim = dim3(kThreads, 1, 1);
    params.sharedMemBytes = 0;

    int64_t n = state->n;
    const float* input = x;
    float* output = y;
    void* args[] = {&input, &output, &n};
    params.kernelParams = args;
    params.extra = nullptr;

    check_cuda(
        cudaGraphExecKernelNodeSetParams(
            state->executable, state->kernel_node, &params
        ),
        "cudaGraphExecKernelNodeSetParams"
    );
}
} // namespace

void* gelu_graph_create(torch::Tensor x, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(y.is_cuda() && y.is_contiguous(), "y must be contiguous CUDA");
    TORCH_CHECK(y.scalar_type() == at::kFloat, "y must be float32");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto* state = new GeluGraph();
    state->n = x.numel();
    state->device = x.get_device();

    if (state->n == 0) {
        return state;
    }

    // Capture on a temporary nonblocking stream so capture also works when the
    // caller's current stream is the legacy default stream.
    cudaStream_t capture_stream = nullptr;
    check_cuda(
        cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags"
    );

    cudaError_t status =
        cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) {
        cudaStreamDestroy(capture_stream);
        delete state;
        check_cuda(status, "cudaStreamBeginCapture");
    }

    gelu_kernel<<<gelu_blocks(state->n), kThreads, 0, capture_stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), state->n
    );

    status = cudaStreamEndCapture(capture_stream, &state->graph);
    cudaStreamDestroy(capture_stream);
    check_cuda(status, "cudaStreamEndCapture");

    size_t node_count = 0;
    check_cuda(cudaGraphGetNodes(state->graph, nullptr, &node_count),
               "cudaGraphGetNodes");
    std::vector<cudaGraphNode_t> nodes(node_count);
    check_cuda(cudaGraphGetNodes(state->graph, nodes.data(), &node_count),
               "cudaGraphGetNodes");

    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        check_cuda(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
        if (type == cudaGraphNodeTypeKernel) {
            state->kernel_node = node;
            break;
        }
    }
    TORCH_CHECK(state->kernel_node != nullptr, "Captured GELU kernel node not found");

    check_cuda(
        cudaGraphInstantiate(&state->executable, state->graph, 0),
        "cudaGraphInstantiate"
    );
    return state;
}

void gelu_graph_replay(void* graph, torch::Tensor x, torch::Tensor y) {
    auto* state = static_cast<GeluGraph*>(graph);
    TORCH_CHECK(state != nullptr, "Invalid GELU graph");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous(),
                "x must be contiguous CUDA float32");
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kFloat && y.is_contiguous(),
                "y must be contiguous CUDA float32");
    TORCH_CHECK(x.numel() == state->n && y.numel() == state->n,
                "Tensor size changed after GELU graph capture");
    TORCH_CHECK(x.get_device() == state->device && y.get_device() == state->device,
                "Tensor device changed after GELU graph capture");

    c10::cuda::CUDAGuard device_guard(x.device());
    if (state->n == 0) {
        return;
    }

    set_kernel_params(state, x.data_ptr<float>(), y.data_ptr<float>());
    check_cuda(
        cudaGraphLaunch(state->executable, at::cuda::getCurrentCUDAStream()),
        "cudaGraphLaunch"
    );
}

void gelu_graph_destroy(void* graph) {
    auto* state = static_cast<GeluGraph*>(graph);
    if (state == nullptr) {
        return;
    }

    int old_device = -1;
    cudaGetDevice(&old_device);
    cudaSetDevice(state->device);
    if (state->executable != nullptr) {
        cudaGraphExecDestroy(state->executable);
    }
    if (state->graph != nullptr) {
        cudaGraphDestroy(state->graph);
    }
    if (old_device >= 0) {
        cudaSetDevice(old_device);
    }
    delete state;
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
        self._graph = None
        self._graph_n = None
        self._graph_device = None

    def forward(self, x):
        y = torch.empty_like(x)

        n = x.numel()
        device = x.device.index
        if (
            self._graph is None
            or self._graph_n != n
            or self._graph_device != device
        ):
            self._graph = self._gelu.capture(x, y)
            self._graph_n = n
            self._graph_device = device

        self._gelu.replay(self._graph, x, y)
        return y
