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

// Single fused kernel: vec4 main path via grid-stride loop, plus scalar tail
// (indices [rem_base, rem_base + rem)) handled by threads with tid < rem.
__global__ void gelu_fused_kernel(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int64_t n4, int64_t rem_base, int64_t rem) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int64_t i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        float4 r;
        r.x = gelu_tanh_scalar(v.x);
        r.y = gelu_tanh_scalar(v.y);
        r.z = gelu_tanh_scalar(v.z);
        r.w = gelu_tanh_scalar(v.w);
        out4[i] = r;
    }
    if (tid < rem) {
        out[rem_base + tid] = gelu_tanh_scalar(in[rem_base + tid]);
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

    const int threads = 256;
    int64_t n4 = n / 4;
    int64_t rem_base = n4 * 4;
    int64_t rem = n - rem_base;

    int64_t work = n4 > rem ? n4 : rem;
    int64_t blocks = (work + threads - 1) / threads;
    if (blocks < 1) blocks = 1;

    gelu_fused_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        in_ptr, out_ptr, n4, rem_base, rem);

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
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel.
    Each call issues exactly one kernel launch; the scalar tail is folded into
    the main kernel. Reads the input once and writes the output once.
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
