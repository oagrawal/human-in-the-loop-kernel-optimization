import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


gelu_cpp_source = r"""
#include <torch/extension.h>
#include <cstdint>

uint64_t create_gelu_graph(torch::Tensor x, torch::Tensor y);
void replay_gelu_graph(uint64_t handle, torch::Tensor x, torch::Tensor y);
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#define CUDA_CHECK(call) \
    TORCH_CHECK((call) == cudaSuccess, #call " failed: ", cudaGetErrorString(call))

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

struct GeluGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    int64_t n = 0;
    int blocks = 0;
};

static void check_tensors(const torch::Tensor& x, const torch::Tensor& y) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat,
                "x and y must be float32");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(),
                "x and y must be contiguous");
    TORCH_CHECK(x.device() == y.device(), "x and y must be on the same device");
    TORCH_CHECK(x.numel() == y.numel(), "x and y must have the same number of elements");
}

static void update_kernel_params(
    GeluGraph* graph,
    const torch::Tensor& x,
    const torch::Tensor& y
) {
    if (graph->kernel_node == nullptr) {
        return;
    }

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t n = graph->n;

    void* kernel_params[] = {&x_ptr, &y_ptr, &n};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vectorized_kernel);
    params.gridDim = dim3(graph->blocks, 1, 1);
    params.blockDim = dim3(256, 1, 1);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_params;
    params.extra = nullptr;

    CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        graph->exec, graph->kernel_node, &params));
}

uint64_t create_gelu_graph(torch::Tensor x, torch::Tensor y) {
    check_tensors(x, y);
    c10::cuda::CUDAGuard device_guard(x.device());

    auto* graph = new GeluGraph();
    graph->n = x.numel();

    constexpr int threads = 256;
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    graph->blocks = static_cast<int>(
        (graph->n + elements_per_block - 1) / elements_per_block
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (graph->n > 0) {
        gelu_vectorized_kernel<<<graph->blocks, threads, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), graph->n);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph->graph));

    size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph->graph, nullptr, &node_count));
    if (node_count > 0) {
        std::vector<cudaGraphNode_t> nodes(node_count);
        CUDA_CHECK(cudaGraphGetNodes(graph->graph, nodes.data(), &node_count));
        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel) {
                graph->kernel_node = node;
                break;
            }
        }
    }

    CUDA_CHECK(cudaGraphInstantiate(&graph->exec, graph->graph, 0));

    if (graph->kernel_node != nullptr) {
        update_kernel_params(graph, x, y);
    }

    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(graph));
}

void replay_gelu_graph(uint64_t handle, torch::Tensor x, torch::Tensor y) {
    auto* graph = reinterpret_cast<GeluGraph*>(static_cast<uintptr_t>(handle));
    TORCH_CHECK(graph != nullptr, "invalid GELU graph handle");
    check_tensors(x, y);
    TORCH_CHECK(x.numel() == graph->n, "input shape does not match graph");

    c10::cuda::CUDAGuard device_guard(x.device());
    update_kernel_params(graph, x, y);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());
    CUDA_CHECK(cudaGraphLaunch(graph->exec, stream));
}
"""

gelu_extension = load_inline(
    name="fused_gelu_cuda_graph",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["create_gelu_graph", "replay_gelu_graph"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._graphs = {}

    def forward(self, x):
        if not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous():
            raise ValueError("x must be a contiguous CUDA float32 tensor")

        # An empty input requires no kernel launch.
        if x.numel() == 0:
            return torch.empty_like(x)

        key = (x.device.index, tuple(x.shape))
        y = torch.empty_like(x)

        handle = self._graphs.get(key)
        if handle is None:
            handle = gelu_extension.create_gelu_graph(x, y)
            self._graphs[key] = handle

        gelu_extension.replay_gelu_graph(handle, x, y)
        return y
