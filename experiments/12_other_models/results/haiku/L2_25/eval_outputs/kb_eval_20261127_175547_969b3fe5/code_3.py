import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune the algorithm for the real shape.
# Autotuning runs on the first forward call (warmup).
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused kernel on NCHW (contiguous) conv output:
#   out[n,0,p] = tanh(tanh(min_c(y[n,c,p] + bias[c])))
# One thread per 4 consecutive pixels. Each channel step is a float4 load, so a warp
# reads 512 contiguous bytes per channel (fully coalesced). The min stays in registers.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void min_bias_tanh2_nchw_kernel(const float4* __restrict__ y4,
                                           const float* __restrict__ bias,
                                           float4* __restrict__ out4,
                                           int C, int HW4, int total4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 pixels
    if (i >= total4) return;

    int n  = i / HW4;
    int p4 = i - n * HW4;
    const float4* base = y4 + (size_t)n * C * HW4 + p4;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        float4 v = base[(size_t)c * HW4];   // coalesced across the warp
        float b = __ldg(bias + c);          // uniform across the warp, broadcast
        m.x = fminf(m.x, v.x + b);
        m.y = fminf(m.y, v.y + b);
        m.z = fminf(m.z, v.z + b);
        m.w = fminf(m.w, v.w + b);
    }

    out4[i] = make_float4(tanhf(tanhf(m.x)), tanhf(tanhf(m.y)),
                          tanhf(tanhf(m.z)), tanhf(tanhf(m.w)));
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(), "fused_min_bias_tanh2: y must be NCHW contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;
    TORCH_CHECK(HW % 4 == 0, "fused_min_bias_tanh2: H*W must be divisible by 4");
    int64_t HW4 = HW / 4;
    int64_t total4 = N * HW4;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total4 == 0) return out;

    const int block = 256;
    const int grid = (int)((total4 + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nchw_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        (int)C, (int)HW4, (int)total4);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nchw",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (TF32 tensor cores, NCHW, cuDNN autotuned) followed by a
    fused channel-wise min with bias add and double tanh.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        # Bias-free conv on NCHW tensors (no layout copies); bias is applied inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None)
        return self.fused.fused_min_bias_tanh2_cuda(y, self.conv.bias.contiguous())


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
