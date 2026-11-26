import torch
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

struct GeluGraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
};

static std::mutex gelu_graph_mutex;
static std::map<std::pair<int, int64_t>, GeluGraphEntry> gelu_graph_cache;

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

    const int device = x.get_device();
    const auto key = std::make_pair(device, n);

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

    std::lock_guard<std::mutex> lock(gelu_graph_mutex);
    auto it = gelu_graph_cache.find(key);

    if (it == gelu_graph_cache.end()) {
        GeluGraphEntry entry;

        C10_CUDA_CHECK(cudaGraphCreate(&entry.graph, 0));
        C10_CUDA_CHECK(cudaGraphAddKernelNode(
            &entry.kernel_node, entry.graph, nullptr, 0, &params
        ));
        C10_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, 0));

        it = gelu_graph_cache.emplace(key, entry).first;
    }

    auto& entry = it->second;

    // Update the cached graph node with this call's tensor addresses.
    C10_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(
        entry.exec, entry.kernel_node, &params
    ));

    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(device).stream();
    C10_CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));

    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_graph_cuda",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_extension.gelu_cuda(x)
