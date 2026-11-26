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
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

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

static void check_cuda(cudaError_t status, const char* operation) {
    TORCH_CHECK(
        status == cudaSuccess,
        operation,
        " failed: ",
        cudaGetErrorString(status)
    );
}

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    std::mutex mutex;
};

// Entries are keyed by device and element count. Keep the graph alive because
// its node handle is used to update the executable's kernel parameters.
static std::map<std::pair<int, int64_t>, std::shared_ptr<GraphEntry>> graph_cache;
static std::mutex graph_cache_mutex;

static std::shared_ptr<GraphEntry> get_or_create_graph(
    int device,
    int64_t n,
    const float* x_ptr,
    float* y_ptr
) {
    const auto key = std::make_pair(device, n);
    std::lock_guard<std::mutex> cache_lock(graph_cache_mutex);

    auto it = graph_cache.find(key);
    if (it != graph_cache.end()) {
        return it->second;
    }

    auto entry = std::make_shared<GraphEntry>();
    check_cuda(cudaGraphCreate(&entry->graph, 0), "cudaGraphCreate");

    constexpr int threads = 256;
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    int64_t kernel_n = n;
    const float* kernel_x = x_ptr;
    float* kernel_y = y_ptr;
    void* kernel_args[] = {&kernel_x, &kernel_y, &kernel_n};

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vectorized_kernel);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    check_cuda(
        cudaGraphAddKernelNode(
            &entry->kernel_node,
            entry->graph,
            nullptr,
            0,
            &params
        ),
        "cudaGraphAddKernelNode"
    );

    check_cuda(
        cudaGraphInstantiate(&entry->executable, entry->graph, 0),
        "cudaGraphInstantiate"
    );

    graph_cache.emplace(key, entry);
    return entry;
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

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    auto entry = get_or_create_graph(x.get_device(), n, x_ptr, y_ptr);

    // Updating node parameters and submitting the replay are serialized for
    // each cached executable.
    std::lock_guard<std::mutex> entry_lock(entry->mutex);

    int64_t kernel_n = n;
    void* kernel_args[] = {&x_ptr, &y_ptr, &kernel_n};

    constexpr int threads = 256;
    constexpr int64_t elements_per_block = threads * 4;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vectorized_kernel);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    check_cuda(
        cudaGraphExecKernelNodeSetParams(
            entry->executable,
            entry->kernel_node,
            &params
        ),
        "cudaGraphExecKernelNodeSetParams"
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    check_cuda(
        cudaGraphLaunch(entry->executable, stream),
        "cudaGraphLaunch"
    );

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
