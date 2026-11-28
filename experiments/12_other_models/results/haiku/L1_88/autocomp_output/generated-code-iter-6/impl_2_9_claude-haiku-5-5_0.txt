import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

#define GELU_UNROLL 4
#define GELU_THREADS 256

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Vectorized grid-stride body with per-thread ILP unrolling.
// Each thread issues GELU_UNROLL independent float4 loads before any compute/store.
__global__ void gelu_kernel_vec4(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n4) {
    const int64_t base   = (int64_t)blockIdx.x * blockDim.x * GELU_UNROLL + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x * GELU_UNROLL;

    for (int64_t i = base; i < n4; i += stride) {
        float4 v[GELU_UNROLL];
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            int64_t j = i + (int64_t)k * blockDim.x;
            v[k] = (j < n4) ? in[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            int64_t j = i + (int64_t)k * blockDim.x;
            if (j < n4) {
                float4 r;
                r.x = gelu_scalar(v[k].x);
                r.y = gelu_scalar(v[k].y);
                r.z = gelu_scalar(v[k].z);
                r.w = gelu_scalar(v[k].w);
                out[j] = r;
            }
        }
    }
}

// Scalar tail for elements not covered by float4 chunks (grid-stride).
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

// One-time device query: resident grid = SMs * blocks-per-SM for the vec4 kernel.
static int get_persistent_grid(int threads) {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int bpsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, gelu_kernel_vec4, threads, 0);
        if (bpsm < 1) bpsm = 1;
        if (sms < 1) sms = 1;
        cached = sms * bpsm;
    }
    return cached;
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

    const int threads = GELU_THREADS;
    const int64_t n4 = n / 4;

    if (n4 > 0) {
        // Persistent launch: a resident grid that the grid-stride loop fills.
        int64_t resident = (int64_t)get_persistent_grid(threads);
        int64_t needed = (n4 + threads - 1) / threads;
        int64_t blocks64 = std::min(resident, needed);
        if (blocks64 < 1) blocks64 = 1;
        if (blocks64 > 2147483647LL) blocks64 = 2147483647LL;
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
    name="gelu_fused_fp32_persistent",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) fused into a single custom CUDA kernel.
    Uses a persistent, device-sized grid with grid-stride looping and per-thread
    ILP unrolling of float4 loads to keep memory requests continuously in flight.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_forward(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim)]


def get_init_inputs():
    return []
