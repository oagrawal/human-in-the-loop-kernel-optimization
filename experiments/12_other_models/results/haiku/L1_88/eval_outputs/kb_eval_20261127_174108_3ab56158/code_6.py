import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Two-stage register double buffer: UNROLL float4 chunks per stage.
#define GELU_UNROLL 2

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu_vec4(float4 v) {
    float4 r;
    r.x = gelu_scalar(v.x);
    r.y = gelu_scalar(v.y);
    r.z = gelu_scalar(v.z);
    r.w = gelu_scalar(v.w);
    return r;
}

// Persistent grid-stride kernel with double-buffered (prefetching) loads.
// Thread tid handles float4 chunks at indices:
//   pair p (p = 0,1,...): chunk j = tid + p*step + k*stride, k in [0, GELU_UNROLL)
// where stride = total threads, step = stride * GELU_UNROLL.
// Loads for pair p+1 are issued before stores for pair p, so reads and writes overlap.
__global__ void __launch_bounds__(256)
gelu_kernel_vec4(const float4* __restrict__ in,
                 float4* __restrict__ out,
                 int64_t n4) {
    const int64_t tid    = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t step   = stride * GELU_UNROLL;

    float4 cur[GELU_UNROLL];
    float4 nxt[GELU_UNROLL];

    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);

    // Prologue: load first pair.
    int64_t p = tid;
    #pragma unroll
    for (int k = 0; k < GELU_UNROLL; ++k) {
        int64_t j = p + (int64_t)k * stride;
        cur[k] = (j < n4) ? in[j] : zero;
    }

    for (;;) {
        const int64_t nb = p + step;
        const bool has_next = (nb < n4);

        // Issue loads for the next pair while current pair is still pending.
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            int64_t j = nb + (int64_t)k * stride;
            nxt[k] = (j < n4) ? in[j] : zero;
        }

        // Compute and store the current pair.
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            int64_t j = p + (int64_t)k * stride;
            if (j < n4) {
                out[j] = gelu_vec4(cur[k]);
            }
        }

        if (!has_next) break;

        // Swap buffers.
        #pragma unroll
        for (int k = 0; k < GELU_UNROLL; ++k) {
            cur[k] = nxt[k];
        }
        p = nb;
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
        // Persistent grid: numSMs * blocksPerSM blocks.
        int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int bpsm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, (const void*)gelu_kernel_vec4, threads, 0));
        if (bpsm < 1) bpsm = 1;
        int64_t grid64 = (int64_t)num_sms * (int64_t)bpsm;
        int64_t need = (n4 + threads - 1) / threads;
        if (grid64 > need) grid64 = need;
        if (grid64 > 2147483647LL) grid64 = 2147483647LL;
        int blocks = (int)grid64;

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
    name="gelu_fused_fp32_db2",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) fused into a single persistent CUDA kernel.
    Uses a two-stage register double buffer so that the loads for the next chunk
    overlap with the stores of the current chunk.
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
