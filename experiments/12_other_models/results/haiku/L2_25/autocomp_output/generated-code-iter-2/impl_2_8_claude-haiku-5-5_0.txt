import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused convolution + channel-min + bias + tanh(tanh(.)) kernel.
# The 64-channel conv output is never materialized: each thread computes one
# output pixel, accumulates all output channels in registers, keeps a running
# min, and writes only the [N,1,OH,OW] result.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define IC 16
#define OC 64
#define KS 3
#define TILE 16
#define HALO (TILE + KS - 1)   // 18

// Weights (36 KB) and bias live in constant memory: warp-uniform reads
// are served by the constant cache broadcast and folded into FFMA operands.
__constant__ float c_w[OC * IC * KS * KS];
__constant__ float c_b[OC];

__global__ __launch_bounds__(256)
void conv_min_tanh2_kernel(const float* __restrict__ x, float* __restrict__ out,
                           int H, int W, int OH, int OW) {
    __shared__ float sx[IC][HALO][HALO];

    const int n  = blockIdx.z;
    const int x0 = blockIdx.x * TILE;
    const int y0 = blockIdx.y * TILE;
    const int tid = threadIdx.y * TILE + threadIdx.x;

    // Cooperative load of a 16-channel 18x18 input patch (zero-padded past edges).
    for (int i = tid; i < IC * HALO * HALO; i += 256) {
        int c = i / (HALO * HALO);
        int r = (i / HALO) % HALO;
        int q = i % HALO;
        int gy = y0 + r;
        int gx = x0 + q;
        sx[c][r][q] = (gy < H && gx < W)
            ? x[((size_t)(n * IC + c) * H + gy) * W + gx]
            : 0.f;
    }
    __syncthreads();

    const int ox = x0 + threadIdx.x;
    const int oy = y0 + threadIdx.y;
    if (ox >= OW || oy >= OH) return;

    float m = INFINITY;

    // Process output channels in chunks of 16 to keep accumulators in registers.
    #pragma unroll
    for (int ob = 0; ob < OC; ob += 16) {
        float acc[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = c_b[ob + j];

        #pragma unroll
        for (int ic = 0; ic < IC; ++ic) {
            #pragma unroll
            for (int ky = 0; ky < KS; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < KS; ++kx) {
                    float v = sx[ic][threadIdx.y + ky][threadIdx.x + kx];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc[j] = fmaf(v,
                            c_w[(((ob + j) * IC + ic) * KS + ky) * KS + kx],
                            acc[j]);
                    }
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 16; ++j) m = fminf(m, acc[j]);
    }

    out[((size_t)n * OH + oy) * OW + ox] = tanhf(tanhf(m));
}

torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda(), "conv_min_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "conv_min_tanh2: w must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "conv_min_tanh2: b must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "conv_min_tanh2: x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "conv_min_tanh2: w must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "conv_min_tanh2: b must be float32");
    TORCH_CHECK(x.is_contiguous(), "conv_min_tanh2: x must be contiguous");
    TORCH_CHECK(w.is_contiguous(), "conv_min_tanh2: w must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "conv_min_tanh2: b must be contiguous");
    TORCH_CHECK(x.dim() == 4, "conv_min_tanh2: x must be 4D [N,C,H,W]");
    TORCH_CHECK(x.size(1) == IC, "conv_min_tanh2: input channels must be 16");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == OC && w.size(1) == IC &&
                w.size(2) == KS && w.size(3) == KS,
                "conv_min_tanh2: weight must be [64,16,3,3]");
    TORCH_CHECK(b.numel() == OC, "conv_min_tanh2: bias must have 64 elements");

    const int64_t N = x.size(0);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t OH = H - (KS - 1);
    const int64_t OW = W - (KS - 1);
    TORCH_CHECK(OH > 0 && OW > 0, "conv_min_tanh2: input too small");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (N * OH * OW == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();

    cudaMemcpyToSymbolAsync(c_w, w.data_ptr<float>(),
                            sizeof(float) * OC * IC * KS * KS, 0,
                            cudaMemcpyDeviceToDevice, stream.stream());
    cudaMemcpyToSymbolAsync(c_b, b.data_ptr<float>(),
                            sizeof(float) * OC, 0,
                            cudaMemcpyDeviceToDevice, stream.stream());

    dim3 block(TILE, TILE);
    dim3 grid((OW + TILE - 1) / TILE, (OH + TILE - 1) / TILE, N);

    conv_min_tanh2_kernel<<<grid, block, 0, stream.stream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        (int)H, (int)W, (int)OH, (int)OW);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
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
    Convolution followed by channel-wise min of (conv[c] + bias[c]) and double tanh.
    Convolution, bias add, channel min, and tanh(tanh(.)) are fused into one kernel,
    so the full [N,C,H,W] conv output is never written to or read from global memory.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.conv_min_tanh2_cuda(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
