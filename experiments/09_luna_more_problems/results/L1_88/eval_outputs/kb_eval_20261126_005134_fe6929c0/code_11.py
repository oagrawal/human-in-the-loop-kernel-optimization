import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

int64_t create_gelu_runner();
void destroy_gelu_runner(int64_t handle);
torch::Tensor run_gelu_runner(int64_t handle, torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("create_runner", &create_gelu_runner);
    m.def("destroy_runner", &destroy_gelu_runner);
    m.def("run", &run_gelu_runner);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include <unordered_map>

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

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t kernel_node = nullptr;
    int device = -1;
    int64_t n = 0;
    int blocks = 0;
};

class GeluRunner {
public:
    ~GeluRunner() {
        int previous_device = -1;
        const bool have_previous = (cudaGetDevice(&previous_device) == cudaSuccess);

        for (auto& item : entries_) {
            GraphEntry& entry = item.second;
            if (entry.device >= 0) {
                cudaSetDevice(entry.device);
            }
            if (entry.exec) {
                cudaGraphExecDestroy(entry.exec);
            }
            if (entry.graph) {
                cudaGraphDestroy(entry.graph);
            }
        }

        if (have_previous) {
            cudaSetDevice(previous_device);
        }
    }

    torch::Tensor run(torch::Tensor x) {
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
        const auto key = std::make_pair(device, x.sizes().vec());

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            it = entries_.emplace(key, capture_graph(x, y, n, device)).first;
        }

        GraphEntry& entry = it->second;
        const float* x_ptr = x.data_ptr<float>();
        float* y_ptr = y.data_ptr<float>();
        int64_t n_arg = n;

        void* kernel_args[] = {&x_ptr, &y_ptr, &n_arg};
        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(gelu_kernel);
        params.gridDim = dim3(entry.blocks, 1, 1);
        params.blockDim = dim3(512, 1, 1);
        params.sharedMemBytes = 0;
        params.kernelParams = kernel_args;
        params.extra = nullptr;

        C10_CUDA_CHECK(
            cudaGraphExecKernelNodeSetParams(entry.exec, entry.kernel_node, &params)
        );

        cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
        C10_CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));
        return y;
    }

private:
    GraphEntry capture_graph(
        const torch::Tensor& x,
        const torch::Tensor& y,
        int64_t n,
        int device
    ) {
        constexpr int threads = 512;
        const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

        C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        gelu_kernel<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        GraphEntry entry;
        entry.device = device;
        entry.n = n;
        entry.blocks = blocks;

        C10_CUDA_CHECK(cudaStreamEndCapture(stream, &entry.graph));

        size_t node_count = 0;
        C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nullptr, &node_count));
        std::vector<cudaGraphNode_t> nodes(node_count);
        if (node_count > 0) {
            C10_CUDA_CHECK(cudaGraphGetNodes(entry.graph, nodes.data(), &node_count));
        }

        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeKernel) {
                entry.kernel_node = node;
                break;
            }
        }
        TORCH_CHECK(entry.kernel_node != nullptr, "Could not find the GELU kernel graph node");

        C10_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, 0));
        return entry;
    }

    std::mutex mutex_;
    std::map<std::pair<int, std::vector<int64_t>>, GraphEntry> entries_;
};

static std::mutex g_runners_mutex;
static std::unordered_map<int64_t, std::shared_ptr<GeluRunner>> g_runners;
static int64_t g_next_handle = 1;

int64_t create_gelu_runner() {
    std::lock_guard<std::mutex> lock(g_runners_mutex);
    const int64_t handle = g_next_handle++;
    g_runners.emplace(handle, std::make_shared<GeluRunner>());
    return handle;
}

void destroy_gelu_runner(int64_t handle) {
    std::shared_ptr<GeluRunner> runner;
    {
        std::lock_guard<std::mutex> lock(g_runners_mutex);
        auto it = g_runners.find(handle);
        if (it != g_runners.end()) {
            runner = std::move(it->second);
            g_runners.erase(it);
        }
    }
    runner.reset();
}

torch::Tensor run_gelu_runner(int64_t handle, torch::Tensor x) {
    std::shared_ptr<GeluRunner> runner;
    {
        std::lock_guard<std::mutex> lock(g_runners_mutex);
        auto it = g_runners.find(handle);
        TORCH_CHECK(it != g_runners.end(), "Invalid GELU runner handle");
        runner = it->second;
    }
    return runner->run(std::move(x));
}
"""

_GELU_EXTENSION = None


def _get_gelu_extension():
    global _GELU_EXTENSION
    if _GELU_EXTENSION is None:
        _GELU_EXTENSION = load_inline(
            name="cuda_graph_tanh_gelu_ext",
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
        self._runner_handle = self._gelu.create_runner()

    def forward(self, x):
        return self._gelu.run(self._runner_handle, x)

    def __del__(self):
        try:
            handle = getattr(self, "_runner_handle", None)
            extension = getattr(self, "_gelu", None)
            if handle is not None and extension is not None:
                extension.destroy_runner(handle)
                self._runner_handle = None
        except Exception:
            pass
