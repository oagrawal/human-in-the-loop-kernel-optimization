import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define GELU_THREADS 256
#define GELU_UNROLL 4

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

// Single fused kernel:
//  - vectorized float4 body with per-thread ILP unrolling (grid-stride loop)
//  - scalar tail (n % 4 elements) handled by the first few threads of block 0
//    after the vector work, so there is exactly one launch for every shape.
__global__ void gelu_kernel_fused(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int64_t n) {
    const int64_t n4 = n >> 2;
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(in);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);

    const int64_t base   = (int64_t)blockIdx.x * blockDim.x * GELU_UNROLL + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x * GELU_UNROLL;

    for (int64_t i = base; i < n4; i += stride) {
        float4 v[GELU_UNROLL];
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            int64_t j = i + (int64_t)k * blockDim.x;
            v[k] = (j < n4) ? in4[j] : make_float4(0.f, 0.f, 0.f, 0.f);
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
                out4[j] = r;
            }
        }
    }

    // Tail: at most 3 scalars, handled by threads 0..2 of block 0.
    const int64_t tail_start = n4 << 2;
    const int64_t idx = tail_start + (int64_t)threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x < 3 && idx < n) {
        out[idx] = gelu_scalar(in[idx]);
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_forward: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_forward: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_forward: input must be contiguous");

    auto out = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n > 0) {
        const int64_t n4 = n >> 2;
        const int64_t chunk = (int64_t)GELU_THREADS * GELU_UNROLL;
        int64_t blocks64 = (n4 + chunk - 1) / chunk;
        if (blocks64 < 1) blocks64 = 1;
        if (blocks64 > 2147483647LL) blocks64 = 2147483647LL;

        auto stream = at::cuda::getCurrentCUDAStream();
        gelu_kernel_fused<<<(int)blocks64, GELU_THREADS, 0, stream>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_unroll4_tanh_approx_v2",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) in a single fused CUDA kernel.
    Host-side dispatch is reduced: the extension function is bound once in
    __init__, the scalar tail is folded into the main kernel, and there is
    exactly one kernel launch and one launch-error check per call.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._gelu = gelu_ext.gelu_forward

    def forward(self, x):
        return self._gelu(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim).cuda()]


def get_init_inputs():
    return []
