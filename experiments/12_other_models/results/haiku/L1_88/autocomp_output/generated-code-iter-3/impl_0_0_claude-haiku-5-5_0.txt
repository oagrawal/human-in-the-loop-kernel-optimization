import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define GELU_UNROLL 4
#define GELU_THREADS 256
#define GELU_BLOCKS_PER_SM 8

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu_tanh_vec4(float4 v) {
    float4 r;
    r.x = gelu_tanh_scalar(v.x);
    r.y = gelu_tanh_scalar(v.y);
    r.z = gelu_tanh_scalar(v.z);
    r.w = gelu_tanh_scalar(v.w);
    return r;
}

// Main path: each thread handles GELU_UNROLL float4 chunks per outer iteration.
// All loads for the iteration are issued before any compute/store, so each thread
// keeps several independent 16-byte requests in flight to DRAM.
__global__ void gelu_fused_vec4_unrolled_kernel(const float4* __restrict__ in,
                                                float4* __restrict__ out,
                                                int64_t n4) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t base = tid; base < n4; base += stride * GELU_UNROLL) {
        float4 v[GELU_UNROLL];

        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            const int64_t j = base + (int64_t)k * stride;
            v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j < n4) {
                v[k] = in[j];
            }
        }

        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            const int64_t j = base + (int64_t)k * stride;
            if (j < n4) {
                out[j] = gelu_tanh_vec4(v[k]);
            }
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

    const int threads = GELU_THREADS;
    int64_t n4 = n / 4;
    if (n4 > 0) {
        // Enough blocks so that one pass covers n4 with UNROLL chunks per thread.
        int64_t blocks = (n4 + (int64_t)threads * GELU_UNROLL - 1) / ((int64_t)threads * GELU_UNROLL);

        // Cap at the number of resident blocks; the grid-stride loop covers the rest.
        int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int64_t max_blocks = (int64_t)sm_count * GELU_BLOCKS_PER_SM;
        if (blocks > max_blocks) blocks = max_blocks;
        if (blocks < 1) blocks = 1;

        gelu_fused_vec4_unrolled_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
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
    name="gelu_fused_ext_unrolled",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    with UNROLL=4 independent float4 loads per thread for higher memory-level parallelism.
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
