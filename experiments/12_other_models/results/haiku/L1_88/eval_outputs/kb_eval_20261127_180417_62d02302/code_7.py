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

    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    const int64_t n4 = n / 4;

    if (n4 > 0) {
        // One pass over the data: each block covers threads * GELU_UNROLL float4 chunks.
        int64_t blocks64 = (n4 + (int64_t)threads * GELU_UNROLL - 1) / ((int64_t)threads * GELU_UNROLL);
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
    name="gelu_fused_fp32_unroll4_tanh_approx",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) implemented as a single custom CUDA kernel
    with per-thread ILP unrolling and hardware tanh. The launch is captured once per
    input buffer in a CUDA graph and replayed on subsequent calls to remove per-call
    host dispatch overhead.
    """
    def __init__(self):
        super().__init__()
        self._key = None
        self._graph = None
        self._static_in = None
        self._static_out = None

    def forward(self, x):
        key = (x.data_ptr(), tuple(x.shape), x.dtype, x.device)
        if key != self._key:
            # Warm up on a side stream so lazy initialization happens outside capture.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                gelu_ext.gelu_forward(x)
            torch.cuda.current_stream().wait_stream(s)

            # Capture a single GELU kernel launch.
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_out = gelu_ext.gelu_forward(x)

            # Keep a reference to the input so its storage (and data_ptr) stays valid.
            self._static_in = x
            self._key = key

        self._graph.replay()
        return self._static_out


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim).cuda()]


def get_init_inputs():
    return []
