import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// GELU (tanh approximation) via the identity:
//   0.5 * (1 + tanh(u)) = sigmoid(2u) = 1 / (1 + exp(-2u))
// so gelu(x) = x / (1 + exp(-2 * inner)), with inner = k * (x + c * x^3).
__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    // inner = k*(x + c*x^3) = k*x*(1 + c*x*x); gelu = x * sigmoid(2*inner)
    float inner2 = -2.0f * k * x * fmaf(c * x, x, 1.0f);
    return __fdividef(x, 1.0f + __expf(inner2));
}

// Main path: each thread handles 8 consecutive floats (two 16-byte float4 loads
// issued back-to-back before any math), grid-stride loop over groups of 8.
__global__ void gelu_fused_vec8_kernel(const float4* __restrict__ in,
                                       float4* __restrict__ out,
                                       int64_t n8) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n8; i += stride) {
        float4 a = in[2 * i];        // both loads in flight together
        float4 b = in[2 * i + 1];
        float4 ra, rb;
        ra.x = gelu_tanh_scalar(a.x);
        ra.y = gelu_tanh_scalar(a.y);
        ra.z = gelu_tanh_scalar(a.z);
        ra.w = gelu_tanh_scalar(a.w);
        rb.x = gelu_tanh_scalar(b.x);
        rb.y = gelu_tanh_scalar(b.y);
        rb.z = gelu_tanh_scalar(b.z);
        rb.w = gelu_tanh_scalar(b.w);
        out[2 * i]     = ra;
        out[2 * i + 1] = rb;
    }
}

// Tail path: up to 7 leftover elements starting at `base`.
__global__ void gelu_fused_tail_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int64_t base,
                                       int64_t n) {
    int64_t i = base + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_tanh_scalar(in[i]);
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
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int threads = 256;
    int64_t n8 = n / 8;
    if (n8 > 0) {
        int64_t blocks = (n8 + threads - 1) / threads;
        gelu_fused_vec8_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n8);
    }

    int64_t rem_base = n8 * 8;
    int64_t rem = n - rem_base;
    if (rem > 0) {
        gelu_fused_tail_kernel<<<1, threads, 0, stream>>>(in_ptr, out_ptr, rem_base, n);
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
    GELU (tanh approximation) computed by a single fused CUDA kernel that
    processes 8 floats per thread via two 16-byte vector loads and stores,
    using the sigmoid identity gelu(x) = x / (1 + exp(-2*inner)).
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
