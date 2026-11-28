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
#define TILE 32

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// ---------------------------------------------------------------------------
// Fused NCHW -> NHWC transpose + zero channel padding.
// x  : [N, C, H, W] contiguous fp32
// xp : [N, H, W, Cpad] contiguous fp32, channels [C, Cpad) are zero.
// Block tile: 32 (hw) x 32 (c) through shared memory so that both the global
// read (contiguous in hw) and the global write (contiguous in c) are coalesced.
// ---------------------------------------------------------------------------
__global__ void nchw_to_nhwc_pad_kernel(const float* __restrict__ x,
                                        float* __restrict__ xp,
                                        int C, int Cpad, int HW) {
    __shared__ float tile[TILE][TILE + 1];   // [hw_local][c_local]

    const int n   = blockIdx.z;
    const int hw0 = blockIdx.x * TILE;
    const int c0  = blockIdx.y * TILE;
    const int tx  = threadIdx.x;   // 0..31
    const int ty  = threadIdx.y;   // 0..7

    // Load phase: coalesced along hw (tx).
    #pragma unroll
    for (int k = 0; k < TILE; k += 8) {
        const int cl = ty + k;
        const int c  = c0 + cl;
        const int hw = hw0 + tx;
        float v = 0.f;
        if (c < C && hw < HW) {
            v = x[((size_t)n * C + c) * HW + hw];
        }
        tile[tx][cl] = v;
    }
    __syncthreads();

    // Store phase: coalesced along c (tx).
    #pragma unroll
    for (int k = 0; k < TILE; k += 8) {
        const int hwl = ty + k;
        const int hw  = hw0 + hwl;
        const int c   = c0 + tx;
        if (hw < HW && c < Cpad) {
            xp[((size_t)n * HW + hw) * Cpad + c] = tile[hwl][tx];
        }
    }
}

torch::Tensor pad_nchw_to_nhwc_cuda(torch::Tensor x, int64_t Cpad) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32,
                "x must be a CUDA float32 tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous (NCHW)");
    TORCH_CHECK(x.dim() == 4, "x must be 4-D [N, C, H, W]");

    const int N = x.size(0);
    const int C = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);
    const int HW = H * W;
    const int Cp = (int)Cpad;
    TORCH_CHECK(Cp >= C, "Cpad must be >= C");

    auto out = torch::empty({N, H, W, Cp}, x.options());
    if (N == 0 || HW == 0 || Cp == 0) return out;

    dim3 grid((HW + TILE - 1) / TILE, (Cp + TILE - 1) / TILE, N);
    dim3 block(TILE, 8);
    auto stream = at::cuda::getCurrentCUDAStream();

    nchw_to_nhwc_pad_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), C, Cp, HW);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---------------------------------------------------------------------------
// Fused reduction: min over channels of (y + bias), then tanh(tanh(.)).
// y is channels-last [N, C, H, W] -> out [N, 1, H, W].
// ---------------------------------------------------------------------------
__global__ void fused_bias_min_tanh_cl_kernel(const float4* __restrict__ y4,
                                              const float4* __restrict__ bias4,
                                              float* __restrict__ out,
                                              int C4, int total_pixels) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels) return;

    const float4* row = y4 + (size_t)p * C4;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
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
    out[p] = tanh2(r);
}

torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be in channels-last (NHWC) memory format");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    TORCH_CHECK(C % 4 == 0, "channel count must be divisible by 4");

    const int total_pixels = N * H * W;
    const int C4 = C / 4;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pixels == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (total_pixels + BLOCK - 1) / BLOCK;

    fused_bias_min_tanh_cl_kernel<<<blocks, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C4, total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = """
torch::Tensor pad_nchw_to_nhwc_cuda(torch::Tensor x, int64_t Cpad);
torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias);
"""

_fused_ext = load_inline(
    name="fused_pad_layout_bias_min_tanh_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["pad_nchw_to_nhwc_cuda", "fused_bias_min_tanh_cl"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d with the input converted to a zero-padded NHWC buffer by a single
    custom transpose+pad kernel (Cpad = roundup(Cin, 4)), so cuDNN consumes a
    channels-last view directly with no internal re-layout. The weight is padded
    the same way (tiny). Then a fused CUDA kernel computes
    min over channels of (conv + bias), followed by tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.in_channels = in_channels
        self.Cpad = (in_channels + 3) // 4 * 4
        # TF32 tensor-core math for cuDNN convolutions; benchmark mode picks the
        # fastest algorithm for this fixed shape.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        Cin = self.in_channels
        Cout = self.conv.out_channels
        kH, kW = self.conv.kernel_size
        Cpad = self.Cpad

        # Single fused pass: NCHW fp32 -> zero-padded NHWC [N, H, W, Cpad].
        xp = _fused_ext.pad_nchw_to_nhwc_cuda(x.contiguous(), Cpad)

        # Zero-padded weight in NHWC layout [Cout, kH, kW, Cpad]; exposed as a
        # channels-last view so cuDNN does not reformat it.
        w = self.conv.weight
        w_nhwc = torch.zeros(Cout, kH, kW, Cpad, device=w.device, dtype=w.dtype)
        w_nhwc[..., :Cin] = w.permute(0, 2, 3, 1)

        # Conv without bias; NHWC-backed views for both input and weight.
        y = F.conv2d(xp.permute(0, 3, 1, 2), w_nhwc.permute(0, 3, 1, 2), None)
        y = y.contiguous(memory_format=torch.channels_last)  # no-op when cuDNN returns NHWC

        return _fused_ext.fused_bias_min_tanh_cl(y, self.conv.bias.contiguous())
