import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x, int sm_count);
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float gelu_one(float v) {
    const float x3 = v * v * v;
    const float t = tanhf(0.7978845608028654f * (v + 0.044715f * x3));
    return (0.5f * v) * (1.0f + t);
}

__global__ void gelu_grid_stride_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    constexpr int elements_per_thread = 4;
    const int64_t step =
        static_cast<int64_t>(gridDim.x) * blockDim.x * elements_per_thread;
    int64_t base =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x)
        * elements_per_thread;

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) |
          reinterpret_cast<uintptr_t>(y)) & 0xF) == 0;

    for (; base < n; base += step) {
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
}

torch::Tensor gelu_cuda(torch::Tensor x, int sm_count) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    constexpr int threads = 256;
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;

    if (n > 0) {
        const int64_t needed_blocks =
            (n + elements_per_block - 1) / elements_per_block;
        const int max_blocks = sm_count * 8;
        const int blocks = static_cast<int>(
            needed_blocks < max_blocks ? needed_blocks : max_blocks
        );

        gelu_grid_stride_kernel<<<blocks, threads, 0,
            at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n
        );
    }
    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_grid_stride_cuda",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._sm_counts = {}

    def forward(self, x):
        device_index = x.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()

        if device_index not in self._sm_counts:
            self._sm_counts[device_index] = (
                torch.cuda.get_device_properties(device_index).multi_processor_count
            )

        return gelu_extension.gelu_cuda(x, self._sm_counts[device_index])
