import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <math.h>

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// NHWC fused kernel: out[n, 0, p] = tanh(tanh(min_c(y[n, p, c] + bias[c])))
// Block: PIX threads, one pixel per thread. Grid: (ceil(HW/PIX), N).
// The block stages PIX consecutive pixels (all C channels) into shared memory
// with coalesced loads. The tile is padded to C+1 floats per pixel to avoid
// shared-memory bank conflicts during the per-pixel channel reduction.
__global__ void fused_bias_min_tanh_nhwc_kernel(const float* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int C, int HW) {
    extern __shared__ float smem[];
    const int PIX = blockDim.x;
    float* tile = smem;                          // PIX * (C+1)
    float* sb   = smem + PIX * (C + 1);          // C

    const int n    = blockIdx.y;
    const int p0   = blockIdx.x * PIX;
    const int npix = min(PIX, HW - p0);
    const float* src = y + ((size_t)n * HW + p0) * (size_t)C;

    // Coalesced global load: consecutive i -> consecutive global addresses.
    const int total_elems = npix * C;
    for (int i = threadIdx.x; i < total_elems; i += PIX) {
        int pl = i / C;
        int c  = i - pl * C;
        tile[pl * (C + 1) + c] = src[i];
    }
    for (int c = threadIdx.x; c < C; c += PIX) {
        sb[c] = bias[c];
    }
    __syncthreads();

    const int pl = threadIdx.x;
    if (pl < npix) {
        float m = INFINITY;
        #pragma unroll 8
        for (int c = 0; c < C; ++c) {
            m = fminf(m, tile[pl * (C + 1) + c] + sb[c]);
        }
        out[(size_t)n * HW + p0 + pl] = tanh2(m);   // coalesced output write
    }
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be channels_last contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N  = y.size(0);
    const int C  = y.size(1);
    const int H  = y.size(2);
    const int W  = y.size(3);
    const int HW = H * W;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if ((long long)N * HW == 0) return out;

    // Pick pixels-per-block so that the shared tile fits in 48 KB.
    int pix = 128;
    while (pix >= 32 &&
           (size_t)(pix * (C + 1) + C) * sizeof(float) > 48 * 1024) {
        pix /= 2;
    }
    TORCH_CHECK(pix >= 32, "channel count too large for shared-memory tile");

    const size_t smem = (size_t)(pix * (C + 1) + C) * sizeof(float);
    dim3 grid((HW + pix - 1) / pix, N);
    dim3 block(pix);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_bias_min_tanh_nhwc_kernel<<<grid, block, smem, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, HW);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution run in channels-last (NHWC) layout so cuDNN's native format is
    used and the full-size NCHW output transpose is eliminated. A shared-memory
    fused CUDA kernel then computes min over channels of (conv + bias),
    followed by tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = x.contiguous(memory_format=torch.channels_last)
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)  # cuDNN NHWC kernel; output channels_last
        y = y.contiguous(memory_format=torch.channels_last)
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
