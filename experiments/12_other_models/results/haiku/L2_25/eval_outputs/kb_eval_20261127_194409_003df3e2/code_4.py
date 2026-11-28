import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune the algorithm for the real shape.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused NCHW kernel:
#   out[n,0,p] = tanh(tanh(min_c(y[n,c,p] + bias[c])))
# Grid: (ceil(HW/64), N). Each block owns 64 consecutive pixels of one image, so tiles
# never cross image boundaries. The block stages bias in shared memory and loads a
# [C][64] tile with coalesced 64-float segments per channel into a padded [C][65] smem
# layout (65-float pitch avoids bank conflicts on the column walk). Then one thread per
# pixel reduces its column over channels and applies the double tanh.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define TILE_P 64
#define PITCH 65
#define FMIN_THREADS 256

__global__ void min_bias_tanh2_nchw_kernel(const float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int C, int HW) {
    extern __shared__ float smem[];
    float* tile = smem;                 // C * PITCH floats
    float* sb = smem + C * PITCH;       // C floats (bias)

    const int n = blockIdx.y;
    const int p0 = blockIdx.x * TILE_P;
    const int valid = min(TILE_P, HW - p0);

    const float* src = y + (size_t)n * C * HW + p0;

    // Stage bias once into shared memory.
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sb[c] = bias[c];
    }

    // Coalesced load: consecutive threads read consecutive pixels of the same channel.
    const int total = C * TILE_P;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        int c = i / TILE_P;
        int lp = i - c * TILE_P;
        if (lp < valid) {
            tile[c * PITCH + lp] = src[(size_t)c * HW + lp];
        }
    }
    __syncthreads();

    // One thread per pixel: min over channels of (y + bias), then double tanh.
    const int t = threadIdx.x;
    if (t < valid) {
        float m = INFINITY;
        #pragma unroll 4
        for (int c = 0; c < C; ++c) {
            m = fminf(m, tile[c * PITCH + t] + sb[c]);
        }
        out[(size_t)n * HW + p0 + t] = tanhf(tanhf(m));
    }
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(), "fused_min_bias_tanh2: y must be contiguous (NCHW)");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (N == 0 || HW == 0) return out;

    dim3 grid((unsigned int)((HW + TILE_P - 1) / TILE_P), (unsigned int)N);
    const size_t smem_bytes = (size_t)(C * PITCH + C) * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nchw_kernel<<<grid, FMIN_THREADS, smem_bytes, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)HW);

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
    Convolution (NCHW, TF32 tensor cores, cuDNN autotuned) followed by a fused
    channel-wise min with bias add and double tanh, using a shared-memory tiled
    reduction that reads the NCHW output directly (no layout conversions).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        # Bias-free conv; bias is applied inside the fused min kernel.
        y = F.conv2d(x, self.conv.weight, None)
        y = y.contiguous()
        bias = self.conv.bias.contiguous()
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
