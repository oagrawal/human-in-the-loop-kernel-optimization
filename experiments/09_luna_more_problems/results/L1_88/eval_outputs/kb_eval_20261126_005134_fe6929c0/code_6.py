import threading

import torch
from torch.utils.cpp_extension import load_inline


gelu_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda_graph(torch::Tensor x);
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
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

struct GeluGraphState {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    int device = -1;
};

static GeluGraphState g_state;
static std::mutex g_mutex;

static int grid_size_for(int64_t n) {
    constexpr int threads = 256;
    constexpr int64_t elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    return static_cast<int>((n + elements_per_block - 1) / elements_per_block);
}

static void destroy_graph_state() {
    if (g_state.graph_exec != nullptr) {
        cudaGraphExecDestroy(g_state.graph_exec);
        g_state.graph_exec = nullptr;
    }
    if (g_state.graph != nullptr) {
        cudaGraphDestroy(g_state.graph);
        g_state.graph = nullptr;
    }
    g_state.kernel_node = nullptr;
    g_state.device = -1;
}

static void initialize_graph(
    const float* x,
    float* y,
    int64_t n,
    cudaStream_t stream,
    int device
) {
    const int blocks = grid_size_for(n);

    C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gelu_vectorized_kernel<<<blocks, 256, 0, stream>>>(x, y, n);
    C10_CUDA_CHECK(cudaStreamEndCapture(stream, &g_state.graph));

    size_t node_count = 0;
    C10_CUDA_CHECK(cudaGraphGetNodes(g_state.graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    C10_CUDA_CHECK(cudaGraphGetNodes(g_state.graph, nodes.data(), &node_count));

    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeKernel) {
            g_state.kernel_node = node;
            break;
        }
    }
    TORCH_CHECK(g_state.kernel_node != nullptr, "Could not find GELU kernel graph node");

    C10_CUDA_CHECK(cudaGraphInstantiate(&g_state.graph_exec, g_state.graph, 0));
    g_state.device = device;
}

torch::Tensor gelu_cuda_graph(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) {
        return y;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    const int device = x.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (g_state.graph_exec == nullptr || g_state.device != device) {
        destroy_graph_state();
        initialize_graph(x.data_ptr<float>(), y.data_ptr<float>(), n, stream, device);
    } else {
        const int blocks = grid_size_for(n);
        const float* x_ptr = x.data_ptr<float>();
        float* y_ptr = y.data_ptr<float>();
        int64_t numel = n;
        void* kernel_args[] = {&x_ptr, &y_ptr, &numel};

        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(gelu_vectorized_kernel);
        params.gridDim = dim3(blocks, 1, 1);
        params.blockDim = dim3(256, 1, 1);
        params.sharedMemBytes = 0;
        params.kernelParams = kernel_args;
        params.extra = nullptr;

        C10_CUDA_CHECK(
            cudaGraphExecKernelNodeSetParams(
                g_state.graph_exec, g_state.kernel_node, &params
            )
        );
    }

    C10_CUDA_CHECK(cudaGraphLaunch(g_state.graph_exec, stream));
    return y;
}
"""

gelu_extension = load_inline(
    name="gelu_cuda_graph_replay",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda_graph"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_extension.gelu_cuda_graph(x)
