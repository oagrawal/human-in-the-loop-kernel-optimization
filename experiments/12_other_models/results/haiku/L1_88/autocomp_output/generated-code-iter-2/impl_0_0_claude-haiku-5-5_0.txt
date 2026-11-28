import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Main path: persistent grid-stride loop, two independent float4 per iteration
// for more loads in flight. Streaming cache hints keep the single-use data
// from displacing reusable lines in L2.
__global__ void gelu_fused_vec4_kernel(const float4* __restrict__ in,
                                       float4* __restrict__ out,
                                       int64_t n4) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n4; i += 2 * stride) {
        float4 a = __ldcs(&in[i]);
        int64_t j = i + stride;
        bool has2 = (j < n4);
        float4 b = has2 ? __ldcs(&in[j]) : make_float4(0.f, 0.f, 0.f, 0.f);

        float4 ra, rb;
        ra.x = gelu_tanh_scalar(a.x);
        ra.y = gelu_tanh_scalar(a.y);
        ra.z = gelu_tanh_scalar(a.z);
        ra.w = gelu_tanh_scalar(a.w);
        __stcs(&out[i], ra);

        if (has2) {
            rb.x = gelu_tanh_scalar(b.x);
            rb.y = gelu_tanh_scalar(b.y);
            rb.z = gelu_tanh_scalar(b.z);
            rb.w = gelu_tanh_scalar(b.w);
            __stcs(&out[j], rb);
        }
    }
}

// Tail path: up to 3 leftover elements starting at `base`.
__global__ void gelu_fused_tail_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int64_t base,
                                       int64_t n) {
    int64_t i = base + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_tanh_scalar(in[i]);
    }
}

torch::Tensor gelu_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_tanh_cuda: input must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_tanh_cuda: input must be float32");

    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = xc.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    int64_t n4 = n / 4;
    if (n4 > 0) {
        // Size the grid to the resident capacity of the device.
        int numSMs = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int blocksPerSM = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM, gelu_fused_vec4_kernel, threads, 0);
        if (blocksPerSM < 1) blocksPerSM = 1;

        int64_t need = (n4 + threads - 1) / threads;
        int64_t cap = (int64_t)numSMs * (int64_t)blocksPerSM;
        unsigned int grid = (unsigned int)std::max<int64_t>(1, std::min(need, cap));

        gelu_fused_vec4_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
    }

    int64_t rem_base = n4 * 4;
    int64_t rem = n - rem_base;
    if (rem > 0) {
        gelu_fused_tail_kernel<<<1, threads, 0, stream>>>(in_ptr, out_ptr, rem_base, n);
    }

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_ext_v2",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    with a persistent grid-stride launch, two float4 loads in flight per thread,
    and streaming cache hints.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_tanh_cuda(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda")]


def get_init_inputs():
    return []
