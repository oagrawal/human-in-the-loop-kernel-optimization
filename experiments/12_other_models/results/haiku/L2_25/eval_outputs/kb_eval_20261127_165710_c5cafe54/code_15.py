import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel: conv (3x3, 16->64 channels, with bias) + channel-min + tanh + tanh.
# The 64-channel intermediate is never materialized in global memory.

fused_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b);
"""

fused_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define IC 16
#define OC 64
#define KS 3
#define TILE 16
#define HALO (TILE + KS - 1)

// Weights and bias live in constant memory: all threads in a warp read the
// same index at the same time, so the constant cache broadcasts each read.
__constant__ float c_w[OC * IC * KS * KS];
__constant__ float c_b[OC];

__global__ void __launch_bounds__(TILE * TILE)
fused_conv_min_tanh_kernel(const float* __restrict__ x,
                           float* __restrict__ y,
                           int H, int W, int OH, int OW) {
    __shared__ float tile[IC][HALO][HALO];

    const int n   = blockIdx.z;
    const int ox0 = blockIdx.x * TILE;
    const int oy0 = blockIdx.y * TILE;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * TILE + tx;

    // Cooperative, bounds-checked load of the 16-channel halo tile.
    for (int i = tid; i < IC * HALO * HALO; i += TILE * TILE) {
        const int c   = i / (HALO * HALO);
        const int r   = (i / HALO) % HALO;
        const int col = i % HALO;
        const int gy  = oy0 + r;
        const int gx  = ox0 + col;
        float v = 0.f;
        if (gy < H && gx < W) {
            v = x[((n * IC + c) * H + gy) * W + gx];
        }
        tile[c][r][col] = v;
    }
    __syncthreads();

    // All threads reached the barrier; out-of-range threads may exit now.
    const int ox = ox0 + tx;
    const int oy = oy0 + ty;
    if (ox >= OW || oy >= OH) return;

    float m = INFINITY;
    #pragma unroll 1
    for (int oc = 0; oc < OC; ++oc) {
        float acc = c_b[oc];
        #pragma unroll
        for (int c = 0; c < IC; ++c) {
            #pragma unroll
            for (int kh = 0; kh < KS; ++kh) {
                #pragma unroll
                for (int kw = 0; kw < KS; ++kw) {
                    acc = fmaf(c_w[((oc * IC + c) * KS + kh) * KS + kw],
                               tile[c][ty + kh][tx + kw],
                               acc);
                }
            }
        }
        m = fminf(m, acc);
    }

    y[(n * OH + oy) * OW + ox] = tanhf(tanhf(m));
}

torch::Tensor fused_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D (N, C, H, W)");
    TORCH_CHECK(x.size(1) == IC, "in_channels must be 16");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == OC && w.size(1) == IC &&
                w.size(2) == KS && w.size(3) == KS,
                "weight must be (64, 16, 3, 3)");
    TORCH_CHECK(b.numel() == OC, "bias must have 64 elements");

    const int N = x.size(0);
    const int H = x.size(2);
    const int W = x.size(3);
    const int OH = H - KS + 1;
    const int OW = W - KS + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "input too small for 3x3 kernel");

    auto out = torch::empty({N, 1, OH, OW}, x.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    cudaMemcpyToSymbolAsync(c_w, w.data_ptr<float>(),
                            sizeof(float) * OC * IC * KS * KS, 0,
                            cudaMemcpyDeviceToDevice, stream.stream());
    cudaMemcpyToSymbolAsync(c_b, b.data_ptr<float>(),
                            sizeof(float) * OC, 0,
                            cudaMemcpyDeviceToDevice, stream.stream());

    dim3 block(TILE, TILE);
    dim3 grid((OW + TILE - 1) / TILE, (OH + TILE - 1) / TILE, N);

    fused_conv_min_tanh_kernel<<<grid, block, 0, stream.stream()>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), H, W, OH, OW);

    return out;
}
"""

fused_ext = load_inline(
    name="fused_conv_min_tanh",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_forward"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Performs Conv2d -> min over channels (keepdim) -> tanh -> tanh,
    with the whole pipeline fused into one custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ext

    def forward(self, x):
        return self.fused.fused_forward(x, self.conv.weight, self.conv.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
