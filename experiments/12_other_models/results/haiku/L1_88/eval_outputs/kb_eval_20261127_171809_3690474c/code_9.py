import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

#define GELU_THREADS 256
#define GELU_UNROLL 4

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Vectorized main body with GELU_UNROLL independent float4 loads per thread.
// Chunks are strided by nthreads so warp accesses remain fully coalesced.
__global__ void gelu_kernel_vec4_unroll(const float4* __restrict__ in,
                                        float4* __restrict__ out,
                                        int64_t n4) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t nthreads = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n4; i += nthreads * GELU_UNROLL) {
        float4 v[GELU_UNROLL];
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            int64_t j = i + (int64_t)u * nthreads;
            if (j < n4) v[u] = in[j];   // all loads issued before any compute
        }
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            int64_t j = i + (int64_t)u * nthreads;
            if (j < n4) {
                float4 r;
                r.x = gelu_scalar(v[u].x);
                r.y = gelu_scalar(v[u].y);
                r.z = gelu_scalar(v[u].z);
                r.w = gelu_scalar(v[u].w);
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

    const int threads = GELU_THREADS;
    int64_t n4 = n / 4;

    if (n4 > 0) {
        // Query device properties once: SM count and max resident blocks per SM.
        static int num_sms = 0;
        static int max_blocks_per_sm = 0;
        static bool initialized = false;
        if (!initialized) {
            int device = 0;
            cudaGetDevice(&device);
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_blocks_per_sm, gelu_kernel_vec4_unroll, threads, 0);
            if (num_sms < 1) num_sms = 1;
            if (max_blocks_per_sm < 1) max_blocks_per_sm = 1;
            initialized = true;
        }

        int64_t work_blocks = (n4 + (int64_t)threads * GELU_UNROLL - 1) /
                              ((int64_t)threads * GELU_UNROLL);
        int64_t resident_cap = (int64_t)num_sms * max_blocks_per_sm;
        int64_t blocks64 = std::min(work_blocks, resident_cap);
        if (blocks64 < 1) blocks64 = 1;
        int blocks = (int)blocks64;

        gelu_kernel_vec4_unroll<<<blocks, threads, 0, stream>>>(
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
    name="gelu_fused_fp32_unroll",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function (tanh approximation),
    fused into a single custom CUDA kernel with unrolled independent loads
    and a device-sized grid.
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
