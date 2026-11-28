import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

#define GELU_UNROLL 4
#define GELU_THREADS 256

// Hardware MUFU-based tanh (sm_75+). Single instruction, max abs error ~2^-11.
__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// GELU(tanh approx) = 0.5 * x * (1 + tanh(k * x * (1 + c * x^2)))
__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x2 = x * x;
    float inner = k * x * fmaf(c, x2, 1.0f);
    float t = fast_tanh(inner);
    // 0.5*x*(1+t) == fma(0.5*x, t, 0.5*x)
    return fmaf(0.5f * x, t, 0.5f * x);
}

// Full tiles: every block handles exactly THREADS * UNROLL float4s.
// No bounds checks, no grid-stride loop, 32-bit index math.
template <int UNROLL>
__global__ void __launch_bounds__(GELU_THREADS)
gelu_full_tiles(const float4* __restrict__ in, float4* __restrict__ out) {
    const int base = blockIdx.x * (GELU_THREADS * UNROLL) + threadIdx.x;

    float4 v[UNROLL];
    #pragma unroll
    for (int k = 0; k < UNROLL; ++k) {
        v[k] = in[base + k * GELU_THREADS];
    }

    #pragma unroll
    for (int k = 0; k < UNROLL; ++k) {
        float4 r;
        r.x = gelu_scalar(v[k].x);
        r.y = gelu_scalar(v[k].y);
        r.z = gelu_scalar(v[k].z);
        r.w = gelu_scalar(v[k].w);
        out[base + k * GELU_THREADS] = r;
    }
}

// Remainder float4s (fewer than THREADS * UNROLL): bounds-checked, one per thread.
__global__ void gelu_kernel_rem(const float4* __restrict__ in,
                                float4* __restrict__ out,
                                int rem_start,
                                int n4) {
    int j = rem_start + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n4) {
        float4 v = in[j];
        float4 r;
        r.x = gelu_scalar(v.x);
        r.y = gelu_scalar(v.y);
        r.z = gelu_scalar(v.z);
        r.w = gelu_scalar(v.w);
        out[j] = r;
    }
}

// Scalar tail for elements not covered by float4 chunks (n % 4).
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
    const int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int64_t n4 = n >> 2;
    TORCH_CHECK(n4 < (int64_t)INT_MAX, "gelu_forward: too many elements for 32-bit float4 indexing");
    const int64_t tail_start = n4 << 2;
    const int64_t tail_count = n - tail_start;

    const int n4_i = (int)n4;
    const int per_tile = GELU_THREADS * GELU_UNROLL;
    const int n_full = n4_i / per_tile;
    const int full_end = n_full * per_tile;

    const float4* in4 = reinterpret_cast<const float4*>(in_ptr);
    float4* out4 = reinterpret_cast<float4*>(out_ptr);

    // Full tiles: no predicates, no 64-bit indexing.
    if (n_full > 0) {
        gelu_full_tiles<GELU_UNROLL><<<n_full, GELU_THREADS, 0, stream>>>(in4, out4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Leftover float4s that do not fill a full tile.
    const int rem = n4_i - full_end;
    if (rem > 0) {
        const int rem_blocks = (rem + GELU_THREADS - 1) / GELU_THREADS;
        gelu_kernel_rem<<<rem_blocks, GELU_THREADS, 0, stream>>>(in4, out4, full_end, n4_i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Scalar tail (n % 4 elements).
    if (tail_count > 0) {
        int64_t blocks64 = (tail_count + GELU_THREADS - 1) / GELU_THREADS;
        int blocks = (int)(blocks64 > 1024 ? 1024 : blocks64);
        gelu_kernel_tail<<<blocks, GELU_THREADS, 0, stream>>>(in_ptr, out_ptr, tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_full_tiles_tanh_approx",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) in a single fused custom CUDA kernel.
    Full tiles run without bounds predication or 64-bit index math; remainder
    and scalar tail are handled by separate kernels.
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
