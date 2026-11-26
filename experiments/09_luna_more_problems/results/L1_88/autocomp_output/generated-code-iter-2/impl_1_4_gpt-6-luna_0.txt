import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_gelu_cuda = load_inline(
    name="fused_gelu_vec4_cuda_ext",
    cpp_sources=r"""
    torch::Tensor gelu_cuda(torch::Tensor x);
    """,
    cuda_sources=r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <c10/cuda/CUDAGuard.h>
    #include <c10/cuda/CUDAException.h>
    #include <cuda_runtime.h>
    #include <stdint.h>
    #include <algorithm>

    __device__ __forceinline__ float gelu_value(float v) {
        const float v3 = v * v * v;
        const float z = 0.7978845608028654f * (v + 0.044715f * v3);
        return 0.5f * v * (1.0f + __tanhf(z));
    }

    __global__ void gelu_kernel(const float* __restrict__ x,
                                float* __restrict__ out,
                                int64_t n) {
        const int64_t tid =
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * blockDim.x;

        if ((reinterpret_cast<uintptr_t>(x) & 15U) == 0U) {
            const float4* __restrict__ x4 =
                reinterpret_cast<const float4*>(x);
            float4* __restrict__ out4 = reinterpret_cast<float4*>(out);
            const int64_t n4 = n / 4;

            for (int64_t i = tid; i < n4; i += stride) {
                const float4 v = x4[i];
                float4 r;
                r.x = gelu_value(v.x);
                r.y = gelu_value(v.y);
                r.z = gelu_value(v.z);
                r.w = gelu_value(v.w);
                out4[i] = r;
            }

            if (tid == 0) {
                for (int64_t i = n4 * 4; i < n; ++i) {
                    out[i] = gelu_value(x[i]);
                }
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

        c10::cuda::CUDAGuard device_guard(x.device());
        auto out = torch::empty_like(x);
        const int64_t n = x.numel();
        if (n == 0) {
            return out;
        }

        constexpr int threads = 256;
        constexpr int max_blocks = 4096;
        const int64_t needed =
            (n + static_cast<int64_t>(threads) * 4 - 1) /
            (static_cast<int64_t>(threads) * 4);
        const int blocks = static_cast<int>(
            std::min<int64_t>(needed, max_blocks));

        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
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
