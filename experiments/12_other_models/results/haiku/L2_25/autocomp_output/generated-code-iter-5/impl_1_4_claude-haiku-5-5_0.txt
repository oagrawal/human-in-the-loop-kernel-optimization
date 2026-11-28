import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 for any remaining fp32 paths and let cuDNN autotune the FP16
# channels_last conv algorithm during the warmup call.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused kernel on FP16 channels_last (NHWC) conv output:
#   out[n,0,p] = tanh(tanh(min_c(float(y[n,p,c]) + bias[c])))
# One thread per output pixel. Each iteration loads 8 FP16 channels as one
# 16-byte uint4, converts them to FP32, and applies the FP32 bias. The running
# min stays in FP32 registers, and the output is FP32 [N,1,H,W].
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void min_bias_tanh2_nhwc_fp16_kernel(const __half* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int HW, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;
    const __half* base = y + ((size_t)n * HW + (size_t)p) * C;

    float m = INFINITY;
    for (int c = 0; c < C; c += 8) {
        uint4 raw = *reinterpret_cast<const uint4*>(base + c);   // 8 halves
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        float4 b0 = *reinterpret_cast<const float4*>(bias + c);
        float4 b1 = *reinterpret_cast<const float4*>(bias + c + 4);
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]);
        float2 f3 = __half22float2(h[3]);
        m = fminf(m, fminf(fminf(f0.x + b0.x, f0.y + b0.y),
                           fminf(f1.x + b0.z, f1.y + b0.w)));
        m = fminf(m, fminf(fminf(f2.x + b1.x, f2.y + b1.y),
                           fminf(f3.x + b1.z, f3.y + b1.w)));
    }
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kHalf, "fused_min_bias_tanh2: y must be float16");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "fused_min_bias_tanh2: y must be channels_last (NHWC) contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(C % 8 == 0, "fused_min_bias_tanh2: C must be divisible by 8");
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;
    int64_t total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options().dtype(torch::kFloat32));
    if (total == 0) return out;

    const int block = 256;
    const int grid = (int)((total + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nhwc_fp16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr<at::Half>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)HW, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc_fp16",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution in FP16 (FP32 accumulation on tensor cores, channels_last, cuDNN
    autotuned), followed by a fused channel-wise min with FP32 bias add and
    double tanh. The output is FP32 [N, 1, H, W].
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        # Single cast + layout change for input and weight.
        x16 = x.to(torch.float16, memory_format=torch.channels_last)
        w16 = self.conv.weight.detach().to(torch.float16, memory_format=torch.channels_last)
        # Bias-free FP16 conv; bias is applied inside the fused min kernel in FP32.
        y = F.conv2d(x16, w16, None)
        y = y.contiguous(memory_format=torch.channels_last)  # no-op if already NHWC
        bias = self.conv.bias.detach().contiguous()
        return self.fused.fused_min_bias_tanh2_cuda(y, bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
