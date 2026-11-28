import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Vectorized main body: streaming (cache-bypassing) float4 loads/stores,
// two float4 chunks per thread per iteration for more memory-level parallelism.
__global__ void gelu_kernel_vec4(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n4) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n4; i += 2 * stride) {
        int64_t j = i + stride;
        float4 a = __ldcs(in + i);
        float4 b = (j < n4) ? __ldcs(in + j) : make_float4(0.f, 0.f, 0.f, 0.f);

        float4 ra, rb;
        ra.x = gelu_scalar(a.x);
        ra.y = gelu_scalar(a.y);
        ra.z = gelu_scalar(a.z);
        ra.w = gelu_scalar(a.w);
        __stcs(out + i, ra);

        if (j < n4) {
            rb.x = gelu_scalar(b.x);
            rb.y = gelu_scalar(b.y);
            rb.z = gelu_scalar(b.z);
            rb.w = gelu_scalar(b.w);
            __stcs(out + j, rb);
        }
    }
}

// Scalar tail for elements not covered by float4 chunks.
__global__ void gelu_kernel_tail(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int64_t start,
                                 int64_t n) {
    int64_t idx = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = gelu_scalar(in[i]);
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_forward: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_forward: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_forward: input must be contiguous");

    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    int64_t n4 = n / 4;

    if (n4 > 0) {
        // Size grid to resident capacity: SM count * 8 blocks (2048 threads/SM / 256),
        // never exceeding the number of blocks needed when each thread handles 2 chunks.
        int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int64_t per_block = 2 * (int64_t)threads;
        int64_t need = (n4 + per_block - 1) / per_block;
        int64_t cap = (int64_t)sm_count * 8;
        int64_t blocks64 = need < cap ? need : cap;
        if (blocks64 < 1) blocks64 = 1;
        int blocks = (int)blocks64;

        gelu_kernel_vec4<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t tail_start = n4 * 4;
    int64_t tail_count = n - tail_start;
    if (tail_count > 0) {
        int64_t blocks64 = (tail_count + threads - 1) / threads;
        int blocks = (int)(blocks64 > 1024 ? 1024 : blocks64);
        gelu_kernel_tail<<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_v2",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function (tanh approximation),
    fused into a single custom CUDA kernel with streaming memory accesses,
    two float4 chunks per thread, and a resident-capacity grid.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_forward(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return []
