import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define GELU_UNROLL 4
#define GELU_THREADS 256

__device__ __forceinline__ float gelu_f(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float a = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k * (x + a * x * x * x)));
}

// Single merged kernel:
//  - vector path: float4 elements [0, n4), each thread handles GELU_UNROLL
//    independent float4 vectors per iteration so loads are issued back-to-back
//    (more bytes in flight per thread).
//  - scalar path: elements [scalar_start, n) handled by the same threads
//    (covers the n % 4 tail, or the whole tensor if misaligned).
// Streaming cache hints (__ldcs / __stcs) mark the data as evict-first.
__global__ void __launch_bounds__(GELU_THREADS)
gelu_fused_kernel(const float* __restrict__ in,
                  float* __restrict__ out,
                  int64_t n,
                  int64_t n4,
                  int64_t scalar_start) {
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);

    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t ustride = stride * GELU_UNROLL;

    int64_t i = tid;

    // Unrolled main loop: all GELU_UNROLL loads are in flight before compute.
    for (; i + (GELU_UNROLL - 1) * stride < n4; i += ustride) {
        float4 v[GELU_UNROLL];
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            v[u] = __ldcs(in4 + i + (int64_t)u * stride);
        }
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            float4 r;
            r.x = gelu_f(v[u].x);
            r.y = gelu_f(v[u].y);
            r.z = gelu_f(v[u].z);
            r.w = gelu_f(v[u].w);
            __stcs(out4 + i + (int64_t)u * stride, r);
        }
    }

    // Remainder of the vector path (fewer than GELU_UNROLL vectors per thread).
    for (; i < n4; i += stride) {
        float4 v = __ldcs(in4 + i);
        float4 r;
        r.x = gelu_f(v.x);
        r.y = gelu_f(v.y);
        r.z = gelu_f(v.z);
        r.w = gelu_f(v.w);
        __stcs(out4 + i, r);
    }

    // Scalar tail (same launch, no second <<<>>>).
    for (int64_t j = scalar_start + tid; j < n; j += stride) {
        __stcs(out + j, gelu_f(__ldcs(in + j)));
    }
}

torch::Tensor gelu_fused_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_fused_cuda: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_fused_cuda: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_fused_cuda: input must be contiguous");

    auto out = torch::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    const bool aligned =
        (reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out_ptr) % 16 == 0);

    const int64_t n4 = aligned ? (n / 4) : 0;
    const int64_t scalar_start = n4 * 4;

    // Work items: vector iterations or scalar elements, whichever dominates.
    const int64_t work = (n4 > (n - scalar_start)) ? n4 : (n - scalar_start);

    // Device-sized persistent grid: SM count x resident blocks per SM.
    static int num_sms = -1;
    static int max_threads_per_sm = -1;
    if (num_sms < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    }
    const int64_t blocks_per_sm = max_threads_per_sm / GELU_THREADS;
    const int64_t device_blocks = (int64_t)num_sms * (blocks_per_sm > 0 ? blocks_per_sm : 1);
    const int64_t blocks_needed = (work + GELU_THREADS - 1) / GELU_THREADS;

    int64_t blocks = blocks_needed < device_blocks ? blocks_needed : device_blocks;
    if (blocks < 1) blocks = 1;

    gelu_fused_kernel<<<(unsigned int)blocks, GELU_THREADS, 0, stream>>>(
        in_ptr, out_ptr, n, n4, scalar_start);

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_fused_cuda(torch::Tensor x);"

_gelu_ext = load_inline(
    name="gelu_fused_ext",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_fused_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) implemented as a single tuned custom CUDA kernel:
    4x unrolled float4 streaming with __ldcs/__stcs, merged scalar tail, device-sized grid.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._gelu_ext = _gelu_ext

    def forward(self, x):
        return self._gelu_ext.gelu_fused_cuda(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return []
