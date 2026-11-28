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

#define BLOCK 256

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Folds one channel tile into a per-pixel running minimum.
// tile: channels-last [N, Ct, Ho, Wo] conv output (no bias), so each pixel's Ct channels are contiguous.
// bias: slice bias[c0 : c0+Ct] already offset by the host.
// run_min: per-pixel running min over previous tiles (read only if !first, written if !last).
// out: [N, 1, Ho, Wo] contiguous, written only on the last tile.
__global__ void fold_min_kernel(const float4* __restrict__ tile4,
                                const float4* __restrict__ bias4,
                                float* __restrict__ run_min,
                                float* __restrict__ out,
                                int C4, int P, int first, int last) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;

    float r0 = first ? INFINITY : run_min[p];
    float4 m = make_float4(r0, r0, r0, r0);

    const float4* row = tile4 + (size_t)p * C4;
    #pragma unroll 4
    for (int c4 = 0; c4 < C4; ++c4) {
        float4 v = row[c4];
        float4 b = __ldg(&bias4[c4]);
        m.x = fminf(m.x, v.x + b.x);
        m.y = fminf(m.y, v.y + b.y);
        m.z = fminf(m.z, v.z + b.z);
        m.w = fminf(m.w, v.w + b.w);
    }

    float r = fminf(fminf(m.x, m.y), fminf(m.z, m.w));
    if (last) {
        out[p] = tanh2(r);
    } else {
        run_min[p] = r;
    }
}

void fold_min_cuda(torch::Tensor tile, torch::Tensor bias, int64_t c0,
                   torch::Tensor run_min, torch::Tensor out,
                   bool first, bool last) {
    TORCH_CHECK(tile.is_cuda() && tile.scalar_type() == torch::kFloat32,
                "tile must be a CUDA float32 tensor");
    TORCH_CHECK(tile.is_contiguous(at::MemoryFormat::ChannelsLast),
                "tile must be in channels-last (NHWC) memory format");
    TORCH_CHECK(tile.dim() == 4, "tile must be 4-D [N, Ct, Ho, Wo]");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(run_min.is_cuda() && run_min.scalar_type() == torch::kFloat32 && run_min.is_contiguous(),
                "run_min must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous(),
                "out must be a contiguous CUDA float32 tensor");

    const int N  = tile.size(0);
    const int Ct = tile.size(1);
    const int Ho = tile.size(2);
    const int Wo = tile.size(3);
    TORCH_CHECK(Ct % 4 == 0, "tile channel count must be divisible by 4");
    TORCH_CHECK(c0 >= 0 && c0 + Ct <= bias.numel(), "bias slice out of range");

    const int P  = N * Ho * Wo;
    const int C4 = Ct / 4;
    if (P == 0) return;
    TORCH_CHECK(run_min.numel() >= P, "run_min too small");
    TORCH_CHECK(out.numel() >= P, "out too small");

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (P + BLOCK - 1) / BLOCK;

    fold_min_kernel<<<blocks, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(tile.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>() + c0),
        run_min.data_ptr<float>(),
        out.data_ptr<float>(),
        C4, P, first ? 1 : 0, last ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

cpp_src = (
    "void fold_min_cuda(torch::Tensor tile, torch::Tensor bias, int64_t c0, "
    "torch::Tensor run_min, torch::Tensor out, bool first, bool last);"
)

_fold_ext = load_inline(
    name="fold_min_tiled_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fold_min_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Output-channel-tiled convolution (channels-last, cuDNN) with a streaming
    min-over-channels reduction. Each tile's conv output stays small enough to be
    L2-resident and is folded into a per-pixel running minimum by a custom kernel.
    The last tile applies bias-add (already inside the fold), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Cache the weight in channels-last layout once (values unchanged).
        self.conv.weight.data = self.conv.weight.data.contiguous(memory_format=torch.channels_last)
        # TF32 tensor-core math for cuDNN convolutions; benchmark mode selects
        # the fastest algorithm for each tile shape.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        C = out_channels
        self.num_tiles = 1
        for T in (4, 8, 2, 1):
            if C % (4 * T) == 0:
                self.num_tiles = T
                break
        self.tile_ch = C // self.num_tiles

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        w = self.conv.weight  # channels-last; slicing dim 0 preserves layout

        run_min = None
        out = None
        for t in range(self.num_tiles):
            c0 = t * self.tile_ch
            c1 = c0 + self.tile_ch
            y = F.conv2d(x, w[c0:c1], None)
            y = y.contiguous(memory_format=torch.channels_last)
            if t == 0:
                N, _, Ho, Wo = y.shape
                run_min = torch.empty(N * Ho * Wo, device=x.device, dtype=torch.float32)
                out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=torch.float32)
            _fold_ext.fold_min_cuda(y, bias, c0, run_min, out,
                                    t == 0, t == self.num_tiles - 1)
        return out
