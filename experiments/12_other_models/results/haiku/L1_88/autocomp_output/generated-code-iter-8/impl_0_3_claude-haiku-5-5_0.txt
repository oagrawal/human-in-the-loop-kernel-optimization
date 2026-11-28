import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define GELU_UNROLL 4
#define GELU_THREADS 256

// Hardware MUFU-based tanh (sm_75+). Single instruction, max abs error ~2^-11.
__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x2 = x * x;
    // inner = k * x * (1 + c * x^2), with the polynomial evaluated as an FMA
    float inner = k * x * fmaf(c, x2, 1.0f);
    return 0.5f * x * (1.0f + fast_tanh(inner));
}

// Vectorized main body with per-thread ILP unrolling.
// Each thread issues GELU_UNROLL independent float4 loads before any compute/store,
// so multiple 16 B requests are in flight per thread.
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

    const int64_t n = x.numel();
    auto out = torch::empty_like(x);
    if (n == 0) {
        return out;
    }

    // Launch configuration cache keyed on numel. The config is a pure function
    // of n, so repeated calls with the same shape skip all host arithmetic.
    static int64_t cached_n = -1;
    static int64_t cached_n4 = 0;
    static int64_t cached_tail_start = 0;
    static int64_t cached_tail_count = 0;
    static int cached_vec_blocks = 0;
    static int cached_tail_blocks = 0;

    if (n != cached_n) {
        cached_n = n;
        cached_n4 = n >> 2;
        cached_tail_start = cached_n4 << 2;
        cached_tail_count = n - cached_tail_start;

        const int64_t per_block = (int64_t)GELU_THREADS * GELU_UNROLL;
        int64_t vb = (cached_n4 + per_block - 1) / per_block;
        if (vb > 2147483647LL) vb = 2147483647LL;
        cached_vec_blocks = (int)vb;

        int64_t tb = (cached_tail_count + GELU_THREADS - 1) / GELU_THREADS;
        cached_tail_blocks = (int)(tb > 1024 ? 1024 : tb);
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    if (cached_n4 > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        gelu_kernel_vec4<<<cached_vec_blocks, GELU_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            cached_n4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (cached_tail_count > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        gelu_kernel_tail<<<cached_tail_blocks, GELU_THREADS, 0, stream>>>(
            in_ptr, out_ptr, cached_tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_unroll4_tanh_approx",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) fused into a single custom CUDA kernel
    with per-thread ILP unrolling and hardware tanh.approx.f32.
    Host dispatch is trimmed: the launch configuration is cached per numel,
    the tail path is skipped when n % 4 == 0, and the entry point is bound
    once at construction.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._gelu_fwd = gelu_ext.gelu_forward

    def forward(self, x):
        return self._gelu_fwd(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return []
