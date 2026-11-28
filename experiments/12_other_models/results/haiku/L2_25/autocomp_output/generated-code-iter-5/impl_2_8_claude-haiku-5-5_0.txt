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

// NCHW input y[N, C, H, W] (contiguous). Thread q handles 4 consecutive hw
// positions (one float4) for sample n. For each channel c the warp reads a
// contiguous float4 segment, so global loads are fully coalesced.
// Bias add, min over channels and tanh(tanh(.)) are fused in one pass.
// tanh is monotonic, so min_c tanh(tanh(v_c)) == tanh(tanh(min_c v_c)).
__global__ void fused_bias_min_tanh_nchw_kernel(const float4* __restrict__ y4,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int HW4, int HW) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (q >= HW4) return;

    const float4* base = y4 + (size_t)n * C * HW4 + q;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float4 v = base[(size_t)c * HW4];
        float b = __ldg(&bias[c]);
        m.x = fminf(m.x, v.x + b);
        m.y = fminf(m.y, v.y + b);
        m.z = fminf(m.z, v.z + b);
        m.w = fminf(m.w, v.w + b);
    }

    float4 r = make_float4(tanh2(m.x), tanh2(m.y), tanh2(m.z), tanh2(m.w));
    // out is [N, 1, H, W] contiguous, so each sample is a contiguous HW block.
    reinterpret_cast<float4*>(out + (size_t)n * HW)[q] = r;
}

torch::Tensor fused_bias_min_tanh_nchw(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous in NCHW format");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;
    TORCH_CHECK(HW % 4 == 0, "H*W must be divisible by 4 for float4 vectorization");

    const int HW4 = HW / 4;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (N == 0 || HW == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((HW4 + BLOCK - 1) / BLOCK, N);

    fused_bias_min_tanh_nchw_kernel<<<grid, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        C, HW4, HW);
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
    Convolution run in the native NCHW layout (no channels-last round-trips),
    followed by a fused CUDA kernel computing:
    min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # TF32 tensor-core math for cuDNN convolutions; benchmark mode picks the
        # fastest algorithm for this fixed shape.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        # Conv without bias on the NCHW input; bias is added inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None)
        y = y.contiguous()
        return _fused_ext.fused_bias_min_tanh_nchw(y, self.conv.bias.contiguous())
