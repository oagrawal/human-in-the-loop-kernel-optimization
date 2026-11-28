import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune the algorithm for the real shape.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define FMIN_PIX 64
#define FMIN_THREADS 256
#define T_THREADS 256

// ---------------------------------------------------------------------------
// NCHW -> NHWC transpose through shared memory.
// One block per (n,h) row. Reads are coalesced along w, writes are contiguous.
// ---------------------------------------------------------------------------
__global__ void nchw_to_nhwc_kernel(const float* __restrict__ x,
                                    float* __restrict__ out,
                                    int C, int H, int W) {
    extern __shared__ float t[];              // W * (C+1) floats
    const int row = blockIdx.x;               // n*H + h
    const int n = row / H;
    const int h = row - n * H;
    const float* src = x + (size_t)n * C * H * W + (size_t)h * W;
    const size_t planeStride = (size_t)H * W;

    // Coalesced read: consecutive threads read consecutive w for fixed c.
    for (int i = threadIdx.x; i < C * W; i += blockDim.x) {
        int c = i / W;
        int w = i - c * W;
        t[w * (C + 1) + c] = src[(size_t)c * planeStride + w];
    }
    __syncthreads();

    // Contiguous write of the NHWC row: out[row][w][c] at flat index w*C + c.
    float* dst = out + (size_t)row * W * C;
    for (int i = threadIdx.x; i < C * W; i += blockDim.x) {
        int w = i / C;
        int c = i - w * C;
        dst[i] = t[w * (C + 1) + c];
    }
}

torch::Tensor nchw_to_nhwc_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "nchw_to_nhwc: x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "nchw_to_nhwc: x must be float32");
    TORCH_CHECK(x.dim() == 4, "nchw_to_nhwc: x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.is_contiguous(), "nchw_to_nhwc: x must be contiguous NCHW");

    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);

    // Allocate NHWC storage, return an NCHW-shaped view with channels_last strides.
    auto out_nhwc = torch::empty({N, H, W, C}, x.options());
    if (N * H * W * C == 0) {
        return out_nhwc.permute({0, 3, 1, 2});
    }

    const int grid = (int)(N * H);
    const size_t smem_bytes = (size_t)W * (size_t)(C + 1) * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();
    nchw_to_nhwc_kernel<<<grid, T_THREADS, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        out_nhwc.data_ptr<float>(),
        (int)C, (int)H, (int)W);

    return out_nhwc.permute({0, 3, 1, 2});
}

// ---------------------------------------------------------------------------
// Fused channel-wise min with bias add and double tanh on channels_last input.
//   out[n,0,p] = tanh(tanh(min_c(y[n,p,c] + bias[c])))
// ---------------------------------------------------------------------------
__global__ void min_bias_tanh2_tiled_kernel(const float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            float* __restrict__ out,
                                            int C, int total) {
    extern __shared__ __align__(16) float smem[];
    const int PAD_C = C + 4;
    float* tile = smem;                       // FMIN_PIX * PAD_C floats
    float* sb = smem + FMIN_PIX * PAD_C;      // C floats (bias)

    const int p0 = blockIdx.x * FMIN_PIX;
    const int valid = min(FMIN_PIX, total - p0);
    const int C4 = C >> 2;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        sb[c] = bias[c];
    }

    const float4* src4 = reinterpret_cast<const float4*>(y + (size_t)p0 * C);
    const int nvec = valid * C4;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
        int lp = i / C4;
        int ch = i - lp * C4;
        float4 v = src4[i];
        *reinterpret_cast<float4*>(tile + lp * PAD_C + ch * 4) = v;
    }
    __syncthreads();

    if (threadIdx.x < valid) {
        const float* row = tile + threadIdx.x * PAD_C;
        float m = INFINITY;
        for (int c = 0; c < C; c += 4) {
            float4 v = *reinterpret_cast<const float4*>(row + c);
            float4 b = *reinterpret_cast<const float4*>(sb + c);
            m = fminf(m, fminf(fminf(v.x + b.x, v.y + b.y),
                               fminf(v.z + b.z, v.w + b.w)));
        }
        out[p0 + threadIdx.x] = tanhf(tanhf(m));
    }
}

torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "fused_min_bias_tanh2: y must be channels_last (NHWC) contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(C % 4 == 0, "fused_min_bias_tanh2: C must be divisible by 4");
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");

    int64_t HW = H * W;
    int64_t total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    const int grid = (int)((total + FMIN_PIX - 1) / FMIN_PIX);
    const size_t smem_bytes = (size_t)(FMIN_PIX * (C + 4) + C) * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_tiled_kernel<<<grid, FMIN_THREADS, smem_bytes, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)total);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor nchw_to_nhwc_cuda(torch::Tensor x);\n"
    "torch::Tensor fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias);"
)

fused_ops = load_inline(
    name="fused_nhwc_transpose_min_bias_tanh2",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["nchw_to_nhwc_cuda", "fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Custom shared-memory NCHW->NHWC transpose (coalesced reads and writes),
    followed by TF32 channels_last convolution (cuDNN autotuned), followed by
    a fused channel-wise min with bias add and double tanh.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous()
        # Returns an NCHW-shaped view whose memory is NHWC (channels_last strides).
        x_cl = self.fused.nchw_to_nhwc_cuda(x)
        w = self.conv.weight.contiguous(memory_format=torch.channels_last)
        # Bias-free conv; bias is applied inside the fused min kernel.
        y = F.conv2d(x_cl, w, None)
        y = y.contiguous(memory_format=torch.channels_last)  # no-op if already NHWC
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
