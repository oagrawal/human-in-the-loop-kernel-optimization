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

// ---------------------------------------------------------------------------
// Shared-memory tiled NCHW -> NHWC transpose.
// Tile is 32 (HW) x 32 (C). Both global reads and writes are coalesced:
//   read  phase: threadIdx.x runs along HW (contiguous in NCHW)
//   write phase: threadIdx.x runs along C  (contiguous in NHWC)
// Padding the tile to 33 columns keeps the column-wise shared reads
// in the write phase free of bank conflicts.
// Block: (32, 8). Grid: (ceil(HW/32), ceil(C/32), N).
// ---------------------------------------------------------------------------
__global__ void nchw_to_nhwc_kernel(const float* __restrict__ in,
                                    float* __restrict__ out,
                                    int C, int HW) {
    __shared__ float tile[32][33];
    const int n  = blockIdx.z;
    const int p0 = blockIdx.x * 32;
    const int c0 = blockIdx.y * 32;

    // Read NCHW: x = HW offset (coalesced), y = C offset
    for (int j = threadIdx.y; j < 32; j += 8) {
        int c = c0 + j;
        int p = p0 + threadIdx.x;
        if (c < C && p < HW) {
            tile[j][threadIdx.x] = in[((size_t)n * C + c) * HW + p];
        }
    }
    __syncthreads();

    // Write NHWC: x = C offset (coalesced), y = HW offset
    for (int j = threadIdx.y; j < 32; j += 8) {
        int p = p0 + j;
        int c = c0 + threadIdx.x;
        if (c < C && p < HW) {
            out[((size_t)n * HW + p) * C + c] = tile[threadIdx.x][j];
        }
    }
}

// Returns an NCHW-shaped tensor whose memory is NHWC (channels_last).
torch::Tensor nchw_to_nhwc_cl(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32,
                "x must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4, "x must be 4-D [N, C, H, W]");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous NCHW");

    const int N  = x.size(0);
    const int C  = x.size(1);
    const int H  = x.size(2);
    const int W  = x.size(3);
    const int HW = H * W;

    // Allocate physical NHWC storage, then view it as NCHW (channels_last strides).
    auto out_nhwc = torch::empty({N, H, W, C}, x.options());
    auto out = out_nhwc.permute({0, 3, 1, 2});
    if ((long long)N * HW * C == 0) return out;

    dim3 block(32, 8);
    dim3 grid((HW + 31) / 32, (C + 31) / 32, N);
    auto stream = at::cuda::getCurrentCUDAStream();
    nchw_to_nhwc_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), C, HW);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// NHWC fused kernel: out[n, 0, p] = tanh(tanh(min_c(y[n, p, c] + bias[c])))
// Block: PIX threads, one pixel per thread. Grid: (ceil(HW/PIX), N).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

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
        out[(size_t)n * HW + p0 + pl] = tanh2(m);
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

cpp_src = r"""
torch::Tensor nchw_to_nhwc_cl(torch::Tensor x);
torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);
"""

_ext = load_inline(
    name="conv_min_tanh_transpose_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["nchw_to_nhwc_cl", "fused_bias_min_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d executed in channels-last (NHWC) layout.
    The NCHW->NHWC input conversion is done by a shared-memory tiled transpose
    kernel with coalesced accesses on both sides. The conv output from cuDNN is
    already channels_last, so no extra conversion is needed before the fused
    kernel that computes min over channels of (conv + bias), followed by
    tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x_cl = _ext.nchw_to_nhwc_cl(x.contiguous())   # NCHW shape, NHWC memory
        w_cl = self.conv.weight.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x_cl, w_cl, None)                # cuDNN NHWC kernel, channels_last output
        return _ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
