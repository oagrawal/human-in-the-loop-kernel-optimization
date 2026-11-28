import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: direct 3x3 convolution (no bias) + channel-wise min over (conv[k] + bias[k])
# + tanh(tanh(.)). One thread per output pixel (n, oh, ow). All 64 output-channel
# accumulators live in registers, so the full conv output never goes to DRAM.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

template<int KOUT>
__global__ void conv_min_tanh2_kernel(const float* __restrict__ x,
                                      const float4* __restrict__ wp,   // [C*KS*KS][KOUT]
                                      const float* __restrict__ bias,  // [KOUT]
                                      float* __restrict__ out,         // [N,1,OH,OW]
                                      int N, int C, int H, int W, int KS,
                                      int OH, int OW) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * OH * OW;
    if (idx >= total) return;

    const int64_t ohw = (int64_t)OH * OW;
    const int n  = (int)(idx / ohw);
    const int64_t r = idx - (int64_t)n * ohw;
    const int oh = (int)(r / OW);
    const int ow = (int)(r - (int64_t)oh * OW);

    float acc[KOUT];
    #pragma unroll
    for (int k = 0; k < KOUT; ++k) acc[k] = 0.f;

    const int64_t HW = (int64_t)H * W;
    const float* xb = x + (int64_t)n * C * HW + (int64_t)oh * W + ow;

    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < KS; ++kh) {
            for (int kw = 0; kw < KS; ++kw) {
                const float v = __ldg(xb + (int64_t)c * HW + kh * W + kw);
                const float4* w = wp + ((c * KS + kh) * KS + kw) * (KOUT / 4);
                #pragma unroll
                for (int k4 = 0; k4 < KOUT / 4; ++k4) {
                    const float4 q = __ldg(w + k4);
                    acc[4 * k4 + 0] += v * q.x;
                    acc[4 * k4 + 1] += v * q.y;
                    acc[4 * k4 + 2] += v * q.z;
                    acc[4 * k4 + 3] += v * q.w;
                }
            }
        }
    }

    float m = INFINITY;
    #pragma unroll
    for (int k = 0; k < KOUT; ++k) {
        m = fminf(m, acc[k] + __ldg(bias + k));
    }
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x,
                                  torch::Tensor wp,
                                  torch::Tensor bias,
                                  int64_t KS) {
    TORCH_CHECK(x.is_cuda(), "conv_min_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(wp.is_cuda(), "conv_min_tanh2: wp must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "conv_min_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_min_tanh2: x must be float32");
    TORCH_CHECK(wp.scalar_type() == torch::kFloat32, "conv_min_tanh2: wp must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "conv_min_tanh2: bias must be float32");
    TORCH_CHECK(x.is_contiguous(), "conv_min_tanh2: x must be contiguous");
    TORCH_CHECK(wp.is_contiguous(), "conv_min_tanh2: wp must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "conv_min_tanh2: bias must be contiguous");
    TORCH_CHECK(x.dim() == 4, "conv_min_tanh2: x must be 4D [N,C,H,W]");

    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t K = bias.numel();
    const int64_t OH = H - KS + 1;
    const int64_t OW = W - KS + 1;

    TORCH_CHECK(K == 64, "conv_min_tanh2: this kernel is specialized for 64 output channels");
    TORCH_CHECK(wp.dim() == 2 && wp.size(0) == C * KS * KS && wp.size(1) == K,
                "conv_min_tanh2: wp must be [C*KS*KS, K]");
    TORCH_CHECK(OH > 0 && OW > 0, "conv_min_tanh2: invalid spatial output size");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    const int64_t total = N * OH * OW;
    if (total == 0) return out;

    const int block = 256;
    const int64_t grid64 = (total + block - 1) / block;
    const int grid = (int)grid64;

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_min_tanh2_kernel<64><<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const float4*>(wp.data_ptr<float>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)N, (int)C, (int)H, (int)W, (int)KS,
        (int)OH, (int)OW);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor wp, "
    "torch::Tensor bias, int64_t KS);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution followed by channel-wise min of (conv + bias) and double tanh,
    computed in a single fused CUDA kernel. The conv output is never materialized.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        K = self.conv.out_channels
        KS = self.conv.kernel_size[0]
        # Weight permuted to [C*KS*KS, K] so each tap's K weights are contiguous.
        wp = self.conv.weight.permute(1, 2, 3, 0).contiguous().view(-1, K)
        bias = self.conv.bias.contiguous()
        return self.fused.conv_min_tanh2_cuda(x, wp, bias, KS)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
