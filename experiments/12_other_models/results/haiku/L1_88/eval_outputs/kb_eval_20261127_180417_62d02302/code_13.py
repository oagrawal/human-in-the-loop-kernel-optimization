import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu4(float4 v) {
    float4 r;
    r.x = gelu_tanh_scalar(v.x);
    r.y = gelu_tanh_scalar(v.y);
    r.z = gelu_tanh_scalar(v.z);
    r.w = gelu_tanh_scalar(v.w);
    return r;
}

// Persistent grid-stride kernel with 4-way unrolling: four independent 16-byte
// loads are issued per thread before any store, keeping more DRAM requests in flight.
__global__ void gelu_fused_vec4_kernel(const float4* __restrict__ in,
                                       float4* __restrict__ out,
                                       int64_t n4) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    for (; i + 3 * stride < n4; i += 4 * stride) {
        float4 v0 = in[i];
        float4 v1 = in[i + stride];
        float4 v2 = in[i + 2 * stride];
        float4 v3 = in[i + 3 * stride];
        out[i]              = gelu4(v0);
        out[i + stride]     = gelu4(v1);
        out[i + 2 * stride] = gelu4(v2);
        out[i + 3 * stride] = gelu4(v3);
    }
    for (; i < n4; i += stride) {
        out[i] = gelu4(in[i]);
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

static const int GELU_THREADS = 256;
static int g_grid_cap = -1;

// Persistent grid size: SMs * max resident blocks per SM (queried once).
static int get_grid_cap() {
    if (g_grid_cap < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int bpsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, gelu_fused_vec4_kernel, GELU_THREADS, 0);
        if (bpsm < 1) bpsm = 1;
        if (sms < 1) sms = 1;
        g_grid_cap = sms * bpsm;
    }
    return g_grid_cap;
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

    int64_t n4 = n / 4;
    if (n4 > 0) {
        int64_t needed = (n4 + GELU_THREADS - 1) / GELU_THREADS;
        int64_t cap = (int64_t)get_grid_cap();
        int64_t blocks = needed < cap ? needed : cap;
        if (blocks < 1) blocks = 1;
        gelu_fused_vec4_kernel<<<(unsigned int)blocks, GELU_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
    }

    int64_t rem_base = n4 * 4;
    int64_t rem = n - rem_base;
    if (rem > 0) {
        gelu_fused_tail_kernel<<<1, GELU_THREADS, 0, stream>>>(in_ptr, out_ptr, rem_base, n);
    }

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    running on a persistent grid-stride schedule with 4-way unrolled 16-byte loads.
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
