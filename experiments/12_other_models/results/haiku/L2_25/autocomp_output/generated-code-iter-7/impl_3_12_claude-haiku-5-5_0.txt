import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <math.h>

#define BLOCK 256

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// y: [N, C, H, W] contiguous (NCHW). Each thread handles one (n, 4 consecutive pixels).
// For each channel c, the 4 pixels are loaded as one float4 (coalesced across threads).
// Computes min_c (y[n,c,hw] + bias[c]) and then tanh(tanh(.)).
// tanh is monotonic, so min_c tanh(tanh(v_c)) == tanh(tanh(min_c v_c)).
__global__ void fused_bias_min_tanh_nchw_kernel(const float4* __restrict__ y4,
                                                const float* __restrict__ bias,
                                                float4* __restrict__ out4,
                                                int C, int HW4, int total4) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total4) return;

    int n = t / HW4;
    int s = t - n * HW4;

    const float4* base = y4 + (size_t)n * C * HW4 + s;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float4 v = __ldg(base + (size_t)c * HW4);
        float b = __ldg(bias + c);
        m.x = fminf(m.x, v.x + b);
        m.y = fminf(m.y, v.y + b);
        m.z = fminf(m.z, v.z + b);
        m.w = fminf(m.w, v.w + b);
    }

    float4 r;
    r.x = tanh2(m.x);
    r.y = tanh2(m.y);
    r.z = tanh2(m.z);
    r.w = tanh2(m.w);

    // out is [N,1,H,W] contiguous: out index of 4 pixels starting at n*HW + 4*s is 4*t.
    out4[t] = r;
}

torch::Tensor fused_bias_min_tanh_nchw(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous (NCHW)");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    TORCH_CHECK((H * W) % 4 == 0, "H*W must be divisible by 4");

    const int HW4 = (H * W) / 4;
    const int total4 = N * HW4;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total4 == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (total4 + BLOCK - 1) / BLOCK;

    fused_bias_min_tanh_nchw_kernel<<<blocks, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        C, HW4, total4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nchw(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nchw_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nchw"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution on the NCHW input as given (no layout transposes), followed by a
    fused CUDA kernel computing: min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        # Conv without bias; bias is added inside the fused reduction kernel.
        y = F.conv2d(x, self.conv.weight, None)
        return _fused_ext.fused_bias_min_tanh_nchw(y, self.conv.bias.contiguous())
