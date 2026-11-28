import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Vectorized main body: each thread handles 8 contiguous floats (two float4 loads).
// Both loads are issued before any compute so more bytes are in flight per thread.
// Streaming cache hints (__ldcs / __stcs) avoid allocating L2 lines for data
// that is streamed once and never reused.
__global__ void gelu_kernel_vec8(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n8) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n8; i += stride) {
        float4 a = __ldcs(in + 2 * i);
        float4 b = __ldcs(in + 2 * i + 1);

        float4 ra, rb;
        ra.x = gelu_scalar(a.x);
        ra.y = gelu_scalar(a.y);
        ra.z = gelu_scalar(a.z);
        ra.w = gelu_scalar(a.w);
        rb.x = gelu_scalar(b.x);
        rb.y = gelu_scalar(b.y);
        rb.z = gelu_scalar(b.z);
        rb.w = gelu_scalar(b.w);

        __stcs(out + 2 * i, ra);
        __stcs(out + 2 * i + 1, rb);
    }
}

// Scalar tail for elements not covered by 8-element chunks.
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

static int get_num_sms() {
    static int num_sms = -1;
    if (num_sms < 0) {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
        if (num_sms <= 0) num_sms = 1;
    }
    return num_sms;
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_forward: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_forward: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_forward: input must be contiguous");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0,
                "gelu_forward: input data pointer must be 16-byte aligned");

    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    int64_t n8 = n / 8;

    if (n8 > 0) {
        // Launch numSM * 8 blocks of 256 threads (2048 threads/SM) for full residency,
        // with the grid-stride loop covering the remainder.
        int64_t blocks64 = (n8 + threads - 1) / threads;
        int64_t max_blocks = (int64_t)get_num_sms() * 8;
        int blocks = (int)(blocks64 > max_blocks ? max_blocks : blocks64);
        if (blocks < 1) blocks = 1;
        gelu_kernel_vec8<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n8);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t tail_start = n8 * 8;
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
    name="gelu_fused_fp32_v2",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function (tanh approximation),
    fused into a single custom CUDA kernel with streaming cache hints and
    two float4 loads per thread.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_forward(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim).cuda()]


def get_init_inputs():
    return []
