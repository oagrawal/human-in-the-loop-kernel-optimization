import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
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

// Persistent-style grid-stride kernel:
//  - each thread handles UNROLL float4 vectors per iteration (all loads issued before compute/stores)
//  - evict-first loads (__ldcs) and streaming stores (__stcs) to protect L2
//  - remainder (n % 4 scalar elements) handled by the same launch
template <int UNROLL>
__global__ void __launch_bounds__(256) gelu_stream_kernel(const float4* __restrict__ in,
                                                          float4* __restrict__ out,
                                                          int64_t n4,
                                                          const float* __restrict__ in_s,
                                                          float* __restrict__ out_s,
                                                          int64_t n_tail_base,
                                                          int64_t n) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t base = tid; base < n4; base += stride * UNROLL) {
        float4 v[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int64_t i = base + (int64_t)u * stride;
            if (i < n4) {
                v[u] = __ldcs(&in[i]);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int64_t i = base + (int64_t)u * stride;
            if (i < n4) {
                float4 r;
                r.x = gelu_tanh_scalar(v[u].x);
                r.y = gelu_tanh_scalar(v[u].y);
                r.z = gelu_tanh_scalar(v[u].z);
                r.w = gelu_tanh_scalar(v[u].w);
                __stcs(&out[i], r);
            }
        }
    }

    // Remainder: fewer than 4 leftover elements, handled by the first threads.
    int64_t i = n_tail_base + tid;
    if (i < n) {
        out_s[i] = gelu_tanh_scalar(in_s[i]);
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

    constexpr int threads = 256;
    constexpr int UNROLL = 4;

    int64_t n4 = n / 4;
    int64_t rem_base = n4 * 4;

    int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int64_t work_blocks = (n4 + (int64_t)threads * UNROLL - 1) / ((int64_t)threads * UNROLL);
    int64_t max_blocks = (int64_t)8 * num_sms;
    int64_t blocks = std::min(work_blocks, max_blocks);
    if (blocks < 1) blocks = 1;

    gelu_stream_kernel<UNROLL><<<(unsigned int)blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(in_ptr),
        reinterpret_cast<float4*>(out_ptr),
        n4,
        in_ptr,
        out_ptr,
        rem_base,
        n);

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_stream_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized, streaming CUDA kernel.
    Reads the input once and writes the output once, with no intermediate tensors.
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
