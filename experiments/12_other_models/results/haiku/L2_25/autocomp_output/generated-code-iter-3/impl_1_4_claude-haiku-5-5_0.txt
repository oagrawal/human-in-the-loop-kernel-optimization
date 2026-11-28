import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 Tensor Core convolutions and let cuDNN autotune the algorithm
# for the fixed shape. The first call pays the autotuning cost.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

fused_epilogue_cpp = r"""
#include <torch/extension.h>
torch::Tensor fused_min_tanh_cuda(torch::Tensor y, torch::Tensor bias);
"""

fused_epilogue_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define MAX_C 1024

// One thread per (n, h, w) output pixel.
// Input y is the raw conv output [N, C, H, W] (NCHW, no bias).
// For each pixel: m = min_c (y[n,c,h,w] + bias[c]), out = tanh(tanh(m)).
// Bias is staged once per block in shared memory.
// Threads in a warp have consecutive pixel indices, so every channel read is coalesced.
__global__ void fused_bias_min_tanh_kernel(
        const float* __restrict__ y,
        const float* __restrict__ bias,
        float* __restrict__ out,
        int C, int HW, long long total_pix) {

    __shared__ float s_bias[MAX_C];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        s_bias[i] = bias[i];
    }
    __syncthreads();

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pix) return;

    long long n = idx / HW;
    long long p = idx - n * HW;
    const float* base = y + n * (long long)C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        float v = base[(long long)c * HW] + s_bias[c];
        m = fminf(m, v);
    }

    // tanh is monotonic, so min commutes with it; apply once per pixel.
    out[idx] = tanhf(tanhf(m));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be 4D [N, C, H, W]");

    y = y.contiguous();
    bias = bias.contiguous();

    const int64_t N = y.size(0), C = y.size(1), H = y.size(2), W = y.size(3);
    TORCH_CHECK(C <= MAX_C, "C exceeds MAX_C for shared-memory bias staging");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");

    const int64_t HW = H * W;
    auto out = torch::empty({N, 1, H, W}, y.options());

    const long long total = (long long)(N * HW);
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);

    fused_bias_min_tanh_kernel<<<blocks, threads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        (int)C, (int)HW, total);

    return out;
}
"""

fused_epilogue = load_inline(
    name="fused_epilogue",
    cpp_sources=fused_epilogue_cpp,
    cuda_sources=fused_epilogue_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d -> channel-wise min (with bias) -> tanh -> tanh.
    The convolution runs through cuDNN with TF32 Tensor Cores (benchmark-selected
    algorithm). The bias add, channel min, and both tanh calls are fused into one
    custom CUDA kernel that reads the conv output once and writes only the
    1-channel result.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()

    def forward(self, x):
        # Convolution without bias; the bias is applied inside the fused kernel.
        y = F.conv2d(x, self.conv.weight, None)
        return fused_epilogue.fused_min_tanh_cuda(y, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width, device="cuda")]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
