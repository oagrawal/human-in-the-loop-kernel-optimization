import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gelu_forward, "CUDA-graph GELU forward");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff = 0.044715f;

    const float x3 = (x * x) * x;
    const float z = kSqrtTwoOverPi * (x + kCubicCoeff * x3);
    const float tanh_z = __tanhf(z);
    return 0.5f * x * (1.0f + tanh_z);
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

struct GeluGraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
};

static std::unordered_map<int, std::unordered_map<int64_t, GeluGraphEntry>>&
graph_cache() {
    static auto* cache =
        new std::unordered_map<int, std::unordered_map<int64_t, GeluGraphEntry>>();
    return *cache;
}

static std::mutex& graph_cache_mutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.numel() % 4 == 0,
                "input element count must be divisible by four");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);

    const int64_t n_vec4 = x.numel() / 4;
    if (n_vec4 == 0) {
        return y;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>(8192, (n_vec4 + threads - 1) / threads));

    const int device = x.get_device();
    const float* input_ptr = x.data_ptr<float>();
    float* output_ptr = y.data_ptr<float>();

    std::lock_guard<std::mutex> lock(graph_cache_mutex());
    auto& entry = graph_cache()[device][n_vec4];

    if (entry.exec == nullptr) {
        void* kernel_args[] = {
            &input_ptr,
            &output_ptr,
            const_cast<int64_t*>(&n_vec4)
        };

        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(gelu_vec4_kernel);
        params.gridDim = dim3(blocks);
        params.blockDim = dim3(threads);
        params.sharedMemBytes = 0;
        params.kernelParams = kernel_args;
        params.extra = nullptr;

        C10_CUDA_CHECK(cudaGraphCreate(&entry.graph, 0));
        C10_CUDA_CHECK(cudaGraphAddKernelNode(
            &entry.kernel_node, entry.graph, nullptr, 0, &params));
        C10_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, 0));
    }

    void* kernel_args[] = {
        &input_ptr,
        &output_ptr,
        const_cast<int64_t*>(&n_vec4)
    };

    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(gelu_vec4_kernel);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(threads);
    params.sharedMemBytes = 0;
    params.kernelParams = kernel_args;
    params.extra = nullptr;

    C10_CUDA_CHECK(
        cudaGraphExecKernelNodeSetParams(entry.exec, entry.kernel_node, &params));
    C10_CUDA_CHECK(cudaGraphLaunch(entry.exec, at::cuda::getCurrentCUDAStream()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
