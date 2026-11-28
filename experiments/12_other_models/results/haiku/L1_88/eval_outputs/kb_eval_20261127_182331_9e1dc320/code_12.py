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

__device__ __forceinline__ float4 gelu_tanh_vec4(float4 v) {
    float4 r;
    r.x = gelu_tanh_scalar(v.x);
    r.y = gelu_tanh_scalar(v.y);
    r.z = gelu_tanh_scalar(v.z);
    r.w = gelu_tanh_scalar(v.w);
    return r;
}

// Persistent grid-stride loop, unrolled by 4 with all loads hoisted.
// Four 16-byte loads are in flight per thread before any compute/store.
__global__ void gelu_fused_vec4_kernel(const float4* __restrict__ in,
                                       float4* __restrict__ out,
                                       int64_t n4) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t i = tid; i < n4; i += 4 * stride) {
        const int64_t i0 = i;
        const int64_t i1 = i + stride;
        const int64_t i2 = i + 2 * stride;
        const int64_t i3 = i + 3 * stride;

        // Issue all loads first (guarded for tail iterations).
        float4 v0 = in[i0];
        float4 v1, v2, v3;
        if (i1 < n4) v1 = in[i1];
        if (i2 < n4) v2 = in[i2];
        if (i3 < n4) v3 = in[i3];

        // Compute and store.
        out[i0] = gelu_tanh_vec4(v0);
        if (i1 < n4) out[i1] = gelu_tanh_vec4(v1);
        if (i2 < n4) out[i2] = gelu_tanh_vec4(v2);
        if (i3 < n4) out[i3] = gelu_tanh_vec4(v3);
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

// Determine a device-sized persistent grid: min(needed blocks, numSMs * blocksPerSM).
static int compute_vec4_grid(int64_t n4, int threads) {
    static int cached_grid = -1;
    static int cached_threads = -1;

    int64_t blocks_needed = (n4 + threads - 1) / threads;
    if (cached_grid < 0 || cached_threads != threads) {
        int device = 0;
        cudaGetDevice(&device);

        int num_sms = 0;
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);

        int blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, gelu_fused_vec4_kernel, threads, 0);

        if (blocks_per_sm < 1) blocks_per_sm = 1;
        if (num_sms < 1) num_sms = 1;

        cached_grid = num_sms * blocks_per_sm;
        cached_threads = threads;
    }

    int64_t grid = blocks_needed < (int64_t)cached_grid ? blocks_needed : (int64_t)cached_grid;
    if (grid < 1) grid = 1;
    return (int)grid;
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

    const int threads = 256;
    int64_t n4 = n / 4;
    if (n4 > 0) {
        int grid = compute_vec4_grid(n4, threads);
        gelu_fused_vec4_kernel<<<grid, threads, 0, stream>>>(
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
    name="gelu_fused_ext_persistent",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    launched as a persistent grid-stride loop sized to the device, with 4x unrolled
    float4 loads kept in flight per thread.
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
