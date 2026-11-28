import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Single fused launch covering `total = n4 + rem` work items.
//   i <  n4 : vectorized path on float4 index i (streaming loads/stores)
//   i >= n4 : scalar path on element rem_base + (i - n4) (tail)
// Grid-stride loop, so the grid can be capped at a persistent size.
__global__ void gelu_fused_kernel(const float4* __restrict__ in4,
                                  float4* __restrict__ out4,
                                  const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int64_t n4,
                                  int64_t rem_base,
                                  int64_t total) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = tid; i < total; i += stride) {
        if (i < n4) {
            float4 v = __ldcs(&in4[i]);
            float4 r;
            r.x = gelu_tanh_scalar(v.x);
            r.y = gelu_tanh_scalar(v.y);
            r.z = gelu_tanh_scalar(v.z);
            r.w = gelu_tanh_scalar(v.w);
            __stcs(&out4[i], r);
        } else {
            int64_t e = rem_base + (i - n4);
            out[e] = gelu_tanh_scalar(in[e]);
        }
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

    const int64_t n4 = n / 4;
    const int64_t rem_base = n4 * 4;
    const int64_t rem = n - rem_base;
    const int64_t total = n4 + rem;

    const float* in_ptr = xc.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;

    // Size the persistent grid to the device: min(full coverage, SMs * blocks/SM).
    static int s_device = -1;
    static int64_t s_cap = 1;
    int device = xc.get_device();
    if (device != s_device) {
        int num_sms = 0;
        int max_blocks_per_sm = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, gelu_fused_kernel, threads, 0));
        s_cap = std::max<int64_t>((int64_t)num_sms * max_blocks_per_sm, 1);
        s_device = device;
    }

    int64_t full = (total + threads - 1) / threads;
    int64_t blocks = std::max<int64_t>(std::min<int64_t>(full, s_cap), 1);

    gelu_fused_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(in_ptr),
        reinterpret_cast<float4*>(out_ptr),
        in_ptr,
        out_ptr,
        n4,
        rem_base,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_ext_v2",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel.
    One launch handles both the vec4 body and the scalar tail; streaming
    cache hints are used for the single-pass data.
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
