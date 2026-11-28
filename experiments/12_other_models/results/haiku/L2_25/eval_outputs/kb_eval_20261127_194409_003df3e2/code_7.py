import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 for any remaining fp32 ops and let cuDNN autotune the FP16 NHWC conv.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Fused kernel on FP16 channels_last (NHWC) input:
#   out[n,0,p] = tanh(tanh(min_c(float(y[n,p,c]) + bias[c])))
# Each block owns 64 consecutive flat pixels. The block loads the contiguous
# 64*C halves of y into padded shared memory with coalesced uint4 loads
# (8 halves per load), stages the fp32 bias in shared memory, then one thread
# per pixel reduces its row over channels in fp32.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

#define FMIN_PIX 64
#define FMIN_THREADS 256

__global__ void min_bias_tanh2_fp16_kernel(const __half* __restrict__ y,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int C, int total) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int PAD_C = C + 8;  // 36 words per row -> conflict-free uint4 row reads
    __half* tile = reinterpret_cast<__half*>(smem_raw);
    float* sb = reinterpret_cast<float*>(smem_raw + (size_t)FMIN_PIX * PAD_C * sizeof(__half));

    const int p0 = blockIdx.x * FMIN_PIX;
    const int valid = min(FMIN_PIX, total - p0);
    const int C8 = C >> 3;

    // Stage fp32 bias once into shared memory.
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sb[c] = bias[c];
    }

    // Coalesced cooperative load of the contiguous valid*C halves (uint4 = 8 halves).
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)p0 * C);
    const int nvec = valid * C8;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
        int lp = i / C8;
        int ch = i - lp * C8;
        uint4 v = src[i];
        *reinterpret_cast<uint4*>(tile + lp * PAD_C + ch * 8) = v;
    }
    __syncthreads();

    // One thread per pixel: fp32 min over channels of (y + bias), then double tanh.
    if (threadIdx.x < valid) {
        const uint4* row = reinterpret_cast<const uint4*>(tile + threadIdx.x * PAD_C);
        float m = INFINITY;
        for (int c8 = 0; c8 < C8; ++c8) {
            const uint4 v = row[c8];
            const float4 b0 = *reinterpret_cast<const float4*>(sb + c8 * 8);
            const float4 b1 = *reinterpret_cast<const float4*>(sb + c8 * 8 + 4);
            const __half2* h = reinterpret_cast<const __half2*>(&v);

            float2 f0 = __half22float2(h[0]);
            float2 f1 = __half22float2(h[1]);
            float2 f2 = __half22float2(h[2]);
            float2 f3 = __half22float2(h[3]);

            m = fminf(m, f0.x + b0.x);
            m = fminf(m, f0.y + b0.y);
            m = fminf(m, f1.x + b0.z);
            m = fminf(m, f1.y + b0.w);
            m = fminf(m, f2.x + b1.x);
            m = fminf(m, f2.y + b1.y);
            m = fminf(m, f3.x + b1.z);
            m = fminf(m, f3.y + b1.w);
        }
        out[p0 + threadIdx.x] = tanhf(tanhf(m));
    }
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

    auto out = torch::empty({N, 1, H, W}, bias.options());
    if (total == 0) return out;

    const int grid = (int)((total + FMIN_PIX - 1) / FMIN_PIX);
    const size_t smem_bytes = (size_t)FMIN_PIX * (C + 8) * sizeof(__half) + (size_t)C * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_fp16_kernel<<<grid, FMIN_THREADS, smem_bytes, stream>>>(
        reinterpret_cast<const __half*>(y.data_ptr<at::Half>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_fp16",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution in FP16 on channels_last (NHWC) tensors using tensor cores
    (cuDNN autotuned, fp32 accumulation), followed by a fused channel-wise
    min with bias add and double tanh computed in fp32 by a custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        # One fused cast + layout conversion of the input to FP16 NHWC.
        x_h = x.to(torch.float16, memory_format=torch.channels_last)
        w_h = self.conv.weight.detach().to(torch.float16, memory_format=torch.channels_last)
        # Bias-free conv; bias is applied inside the fused min kernel in fp32.
        y = F.conv2d(x_h, w_h, None)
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
