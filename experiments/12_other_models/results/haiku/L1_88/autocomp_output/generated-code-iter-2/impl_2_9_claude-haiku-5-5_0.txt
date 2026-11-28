import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Same formula as the original: tanh-approximated GELU with tanhf.
__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu4(const float4 v) {
    float4 r;
    r.x = gelu_scalar(v.x);
    r.y = gelu_scalar(v.y);
    r.z = gelu_scalar(v.z);
    r.w = gelu_scalar(v.w);
    return r;
}

// Vectorized body: grid-stride loop unrolled by 2 to keep two 16-byte loads
// in flight per thread. Streaming cache hints: input is read once, output is
// written once, so neither should displace useful data from L2.
__global__ void gelu_kernel_vec4(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n4) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    int64_t i = idx;
    // Paired pass: both i and i + stride are valid chunks.
    for (; i + stride < n4; i += 2 * stride) {
        float4 a = __ldcs(&in[i]);
        float4 b = __ldcs(&in[i + stride]);
        __stcs(&out[i], gelu4(a));
        __stcs(&out[i + stride], gelu4(b));
    }
    // Remainder pass: at most one chunk per thread left.
    for (; i < n4; i += stride) {
        float4 a = __ldcs(&in[i]);
        __stcs(&out[i], gelu4(a));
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

static int get_num_sms() {
    static int num_sms = -1;
    if (num_sms < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        if (num_sms <= 0) {
            num_sms = 108;  // A100 fallback for the attribute query
        }
    }
    return num_sms;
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
    int64_t n4 = n / 4;

    if (n4 > 0) {
        // Size the grid to the device: keep every SM saturated (8 blocks of
        // 256 threads per SM = 2048 threads/SM on A100), without launching
        // more blocks than there is work for.
        int64_t work_blocks = (n4 + threads - 1) / threads;
        int64_t sm_blocks = (int64_t)get_num_sms() * 8;
        int64_t blocks64 = work_blocks < sm_blocks ? work_blocks : sm_blocks;
        if (blocks64 < 1) blocks64 = 1;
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
    fused into a single custom CUDA kernel with streaming memory access,
    2-way unrolled float4 processing, and SM-aware grid sizing.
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
