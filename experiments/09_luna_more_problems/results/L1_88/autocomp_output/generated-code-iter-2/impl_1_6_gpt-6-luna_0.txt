import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_gelu_cuda = load_inline(
    name="fused_gelu_vec4_cuda_ext",
    cpp_sources="""
    torch::Tensor gelu_cuda(torch::Tensor x);
    """,
    cuda_sources=r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <c10/cuda/CUDAException.h>
    #include <cuda_runtime.h>
    #include <cstdint>
    #include <algorithm>

    __device__ __forceinline__ float gelu_value(float v) {
        const float v3 = v * v * v;
        const float z = 0.7978845608028654f * (v + 0.044715f * v3);
        return 0.5f * v * (1.0f + tanhf(z));
    }

    __global__ void gelu_vec4_kernel(const float* __restrict__ x,
                                     float* __restrict__ out,
                                     int64_t n) {
        const int64_t tid =
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * blockDim.x;

        const bool aligned =
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

        if (aligned) {
            const int64_t vec_n = n / 4;
            const float4* __restrict__ x4 =
                reinterpret_cast<const float4*>(x);
            float4* __restrict__ out4 =
                reinterpret_cast<float4*>(out);

            for (int64_t j = tid; j < vec_n; j += stride) {
                const float4 a = x4[j];
                float4 b;
                b.x = gelu_value(a.x);
                b.y = gelu_value(a.y);
                b.z = gelu_value(a.z);
                b.w = gelu_value(a.w);
                out4[j] = b;
            }

            const int tail = static_cast<int>(n & 3);
            if (blockIdx.x == 0 && threadIdx.x < tail) {
                const int64_t i = (n & ~int64_t(3)) + threadIdx.x;
                out[i] = gelu_value(x[i]);
            }
        } else {
            for (int64_t i = tid; i < n; i += stride) {
                out[i] = gelu_value(x[i]);
            }
        }
    }

    torch::Tensor gelu_cuda(torch::Tensor x) {
        TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
        TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
        TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

        auto out = torch::empty_like(x);
        const int64_t n = x.numel();
        if (n == 0) {
            return out;
        }

        constexpr int threads = 256;
        constexpr int max_blocks = 4096;
        constexpr int64_t elements_per_block = threads * 4;
        const int blocks = static_cast<int>(
            std::min<int64_t>(
                (n + elements_per_block - 1) / elements_per_block,
                max_blocks));

        gelu_vec4_kernel<<<blocks, threads, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        return out;
    }
    """,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _gelu_cuda.gelu_cuda(x)
