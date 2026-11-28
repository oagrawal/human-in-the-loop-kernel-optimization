import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_f(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float a = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k * (x + a * x * x * x)));
}

__device__ __forceinline__ float4 gelu4(float4 v) {
    float4 r;
    r.x = gelu_f(v.x);
    r.y = gelu_f(v.y);
    r.z = gelu_f(v.z);
    r.w = gelu_f(v.w);
    return r;
}

// Each thread handles 8 floats per iteration (two float4 chunks).
// Both loads are issued before any compute to keep two 16-byte
// requests in flight per thread. Streaming hints (evict-first) are
// used because the data is touched exactly once.
// Layout: chunk i and chunk i + n8 are both accessed, so every warp
// instruction touches a contiguous 512-byte region.
__global__ void gelu_vec8_kernel(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n8) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         i < n8;
         i += stride) {
        float4 a = __ldcs(&in[i]);
        float4 b = __ldcs(&in[i + n8]);
        float4 ra = gelu4(a);
        float4 rb = gelu4(b);
        __stcs(&out[i], ra);
        __stcs(&out[i + n8], rb);
    }
}

// Scalar path: handles the tail (or the whole tensor if misaligned).
__global__ void gelu_scalar_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   int64_t start,
                                   int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = start + blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        out[i] = gelu_f(in[i]);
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

    // Number of 8-float chunks processed by the vectorized kernel.
    const int64_t n8 = aligned ? (n / 8) : 0;
    const int threads = 256;

    if (n8 > 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

        // Persistent grid-stride launch: a fixed number of resident blocks
        // (8 per SM) loops over the data.
        int64_t needed = (n8 + threads - 1) / threads;
        int64_t blocks = (int64_t)sms * 8;
        if (blocks > needed) blocks = needed;
        if (blocks < 1) blocks = 1;

        gelu_vec8_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n8);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int64_t tail_start = n8 * 8;
    if (tail_start < n) {
        const int64_t tail_len = n - tail_start;
        int64_t blocks = (tail_len + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        gelu_scalar_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            in_ptr, out_ptr, tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_fused_cuda(torch::Tensor x);"

_gelu_ext = load_inline(
    name="gelu_fused_ext_v2",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_fused_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) fused into a single custom CUDA kernel
    with two-float4-per-thread loads, streaming cache hints, and a persistent
    grid-stride launch.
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
