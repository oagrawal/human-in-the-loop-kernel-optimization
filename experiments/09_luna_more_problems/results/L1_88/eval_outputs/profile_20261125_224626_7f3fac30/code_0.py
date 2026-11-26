import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_gelu_cuda = load_inline(
    name="fused_gelu_cuda_ext",
    cpp_sources="""
    torch::Tensor gelu_cuda(torch::Tensor x);
    """,
    cuda_sources=r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <c10/cuda/CUDAException.h>
    #include <cuda_runtime.h>

    __global__ void gelu_kernel(const float* __restrict__ x,
                                float* __restrict__ out,
                                int64_t n) {
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * blockDim.x;

        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x
                         + threadIdx.x;
             i < n;
             i += stride) {
            const float v = x[i];
            const float v3 = v * v * v;
            const float z = 0.7978845608028654f * (v + 0.044715f * v3);
            out[i] = 0.5f * v * (1.0f + tanhf(z));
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
        const int blocks = static_cast<int>(
            std::min<int64_t>((n + threads - 1) / threads, max_blocks));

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
