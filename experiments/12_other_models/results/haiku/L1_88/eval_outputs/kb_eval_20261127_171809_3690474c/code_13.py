import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define UNROLL 4
#define THREADS 256
#define BLOCKS_PER_SM 8

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu_vec4(float4 v) {
    float4 r;
    r.x = gelu_tanh_scalar(v.x);
    r.y = gelu_tanh_scalar(v.y);
    r.z = gelu_tanh_scalar(v.z);
    r.w = gelu_tanh_scalar(v.w);
    return r;
}

// Persistent grid-stride kernel. Each thread keeps UNROLL independent
// vec4 loads in flight before computing, so DRAM latency is hidden by
// memory-level parallelism rather than only by occupancy.
__global__ void gelu_persistent_kernel(const float4* __restrict__ in,
                                       float4* __restrict__ out,
                                       const float* __restrict__ in_s,
                                       float* __restrict__ out_s,
                                       int64_t n4, int64_t base, int64_t n) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t step = stride * UNROLL;

    int64_t i = tid;
    // Unrolled body: all four indices are guaranteed < n4.
    for (; i + 3 * stride < n4; i += step) {
        float4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            v[u] = __ldcs(&in[i + u * stride]);
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            __stcs(&out[i + u * stride], gelu_vec4(v[u]));
        }
    }
    // Remainder of the vec4 range.
    for (; i < n4; i += stride) {
        __stcs(&out[i], gelu_vec4(__ldcs(&in[i])));
    }
    // Scalar tail (up to 3 elements), distributed across all threads.
    for (int64_t j = base + tid; j < n; j += stride) {
        out_s[j] = gelu_tanh_scalar(in_s[j]);
    }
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

    int device = 0;
    int sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);

    int64_t n4 = n / 4;
    int64_t base = n4 * 4;

    // Blocks needed to give each thread one unrolled chunk, capped at the
    // persistent resident-block count for this device.
    int64_t blocks_needed = (n4 + (int64_t)THREADS * UNROLL - 1) / ((int64_t)THREADS * UNROLL);
    int64_t blocks_resident = (int64_t)sms * BLOCKS_PER_SM;
    int64_t blocks = blocks_needed < blocks_resident ? blocks_needed : blocks_resident;
    if (blocks < 1) blocks = 1;

    gelu_persistent_kernel<<<(unsigned int)blocks, THREADS, 0, stream>>>(
        reinterpret_cast<const float4*>(in_ptr),
        reinterpret_cast<float4*>(out_ptr),
        in_ptr,
        out_ptr,
        n4, base, n);

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_persistent_ilp_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) via a persistent, ILP-unrolled vectorized CUDA kernel.
    The grid is sized to the device's resident-block capacity, and each thread
    keeps four independent float4 loads in flight to saturate DRAM.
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
