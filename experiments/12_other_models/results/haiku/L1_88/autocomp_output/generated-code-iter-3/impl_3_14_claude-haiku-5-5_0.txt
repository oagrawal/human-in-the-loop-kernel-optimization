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

// Persistent grid-stride kernel:
//  - grid-stride vec4 body with streaming (evict-first) loads/stores
//  - block 0, thread 0 handles the up-to-3 leftover scalar elements [base, n)
__global__ void gelu_fused_kernel(const float4* __restrict__ in,
                                  float4* __restrict__ out,
                                  const float* __restrict__ in_s,
                                  float* __restrict__ out_s,
                                  int64_t n4, int64_t base, int64_t n) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n4; i += stride) {
        float4 v = __ldcs(&in[i]);
        float4 r;
        r.x = gelu_tanh_scalar(v.x);
        r.y = gelu_tanh_scalar(v.y);
        r.z = gelu_tanh_scalar(v.z);
        r.w = gelu_tanh_scalar(v.w);
        __stcs(&out[i], r);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t j = base; j < n; ++j) {
            out_s[j] = gelu_tanh_scalar(in_s[j]);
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

    const float* in_ptr = xc.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    int64_t n4 = n / 4;
    int64_t base = n4 * 4;
    int64_t blocks = (n4 + threads - 1) / threads;
    if (blocks < 1) blocks = 1;  // ensures block 0 exists to handle the tail

    // Device-sized persistent grid, computed once and cached.
    static int num_sms = 0, blocks_per_sm = 0;
    static bool init = false;
    if (!init) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, gelu_fused_kernel, threads, 0);
        if (blocks_per_sm < 1) blocks_per_sm = 1;
        init = true;
    }
    int64_t grid = std::min<int64_t>(blocks, (int64_t)num_sms * blocks_per_sm);
    if (grid < 1) grid = 1;  // block 0 must exist for the scalar tail

    gelu_fused_kernel<<<(unsigned int)grid, threads, 0, stream>>>(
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
    name="gelu_fused_persistent_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by one fused, vectorized CUDA kernel launch
    on a persistent, occupancy-matched grid. The scalar tail is handled inside the
    same kernel, and the vec4 traffic uses streaming cache hints since each element
    is touched exactly once.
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
