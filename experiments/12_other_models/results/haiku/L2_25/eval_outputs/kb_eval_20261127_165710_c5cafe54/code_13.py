import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: bias add + channel-min + tanh + tanh, reading the conv output once.
# Each thread handles one output pixel (n, h, w) and loops over channels.
fused_min_tanh_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ conv_out,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int N, int C, int H, int W) {
    extern __shared__ float s_bias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        s_bias[i] = bias[i];
    }
    __syncthreads();

    const int64_t HW = (int64_t)H * (int64_t)W;
    const int64_t total = (int64_t)N * HW;
    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;

    const int64_t n = p / HW;
    const int64_t rem = p - n * HW;  // h * W + w

    // Consecutive threads -> consecutive w, so each channel read is coalesced.
    const float* base = conv_out + n * (int64_t)C * HW + rem;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        float v = base[(int64_t)c * HW] + s_bias[c];
        m = fminf(m, v);
    }

    float t = tanhf(tanhf(m));
    out[p] = t;  // out shape (N, 1, H, W), contiguous
}

torch::Tensor fused_min_tanh(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda(), "conv_out must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(conv_out.scalar_type() == torch::kFloat32, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv_out.is_contiguous(), "conv_out must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D (N, C, H, W)");

    const int N = (int)conv_out.size(0);
    const int C = (int)conv_out.size(1);
    const int H = (int)conv_out.size(2);
    const int W = (int)conv_out.size(3);
    TORCH_CHECK(bias.numel() == C, "bias size must equal number of channels");

    auto out = torch::empty({N, 1, H, W}, conv_out.options());

    const int64_t total = (int64_t)N * H * W;
    const int threads = 256;
    const int64_t blocks64 = (total + threads - 1) / threads;
    const unsigned int blocks = (unsigned int)blocks64;
    const size_t smem = (size_t)C * sizeof(float);

    auto stream = c10::cuda::getCurrentCUDAStream();
    fused_min_tanh_kernel<<<blocks, threads, smem, stream>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W);

    return out;
}
"""

fused_min_tanh_cpp_source = (
    "torch::Tensor fused_min_tanh(torch::Tensor conv_out, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_tanh_ops",
    cpp_sources=fused_min_tanh_cpp_source,
    cuda_sources=fused_min_tanh_source,
    functions=["fused_min_tanh"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (cuDNN, without bias) followed by a fused kernel that applies
    the bias add, channel-wise min, and two tanh activations in one pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        y = F.conv2d(x, self.conv.weight, None)
        return fused_ops.fused_min_tanh(y, self.conv.bias.contiguous())


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
