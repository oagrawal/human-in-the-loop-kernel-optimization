import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_gelu_cuda = load_inline(
    name="fused_gelu_cuda_vec4_ext",
    cpp_sources="""
    torch::Tensor gelu_cuda(torch::Tensor x);
    """,
    cuda_sources=r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <c10/cuda/CUDAException.h>
    #include <cuda_runtime.h>
    #include <cstdint>

    __device__ __forceinline__ float gelu_value(float v) {
        const float v3 = v * v * v;
        const float z = 0.7978845608028654f * (v + 0.044715f * v3);
        return 0.5f * v * (1.0f + tanhf(z));
    }

    __global__ void gelu_kernel(const float* __restrict__ x,
                                float* __restrict__ out,
                                int64_t n,
                                bool input_aligned) {
        const int64_t tid =
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * blockDim.x;

        if (input_aligned) {
            const int64_t n4 = n / 4;
            const float4* __restrict__ x4 =
                reinterpret_cast<const float4*>(x);
            float4* __restrict__ out4 =
                reinterpret_cast<float4*>(out);

            for (int64_t i = tid; i < n4; i += stride) {
                const float4 v = x4[i];
                out4[i] = make_float4(
                    gelu_value(v.x),
                    gelu_value(v.y),
                    gelu_value(v.z),
                    gelu_value(v.w));
            }

            // Process any remaining elements.
            if (tid == 0) {
                for (int64_t i = n4 * 4; i < n; ++i) {
                    out[i] = gelu_value(x[i]);
                }
            }
        } else {
            // Contiguous views may have a storage offset that misaligns float4.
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
        int64_t needed_blocks = (n + threads * 4 - 1) / (threads * 4);
        if (needed_blocks < 1) needed_blocks = 1;
        if (needed_blocks > max_blocks) needed_blocks = max_blocks;
        const int blocks = static_cast<int>(needed_blocks);

        const bool input_aligned =
            (reinterpret_cast<uintptr_t>(x.data_ptr<float>()) & 15u) == 0;

        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), n, input_aligned);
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
