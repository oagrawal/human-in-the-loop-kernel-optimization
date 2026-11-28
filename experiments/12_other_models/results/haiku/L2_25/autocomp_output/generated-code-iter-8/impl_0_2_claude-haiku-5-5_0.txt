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
// Vectorized, coalesced fused reduction: min over channels of (y + bias),
// then tanh(tanh(.)). y is channels-last [N, C, H, W] -> out [N, 1, H, W].
//
// Flat float4 mapping: a block owns PPB consecutive pixels, i.e. the
// contiguous float4 range [p0*C4, (p0+PPB)*C4). Thread t loads float4
// index p0*C4 + t, so each warp issues one contiguous 512-byte request.
// Bias is staged once in shared memory. Each thread reduces its float4
// to a scalar in registers, the scalars are written to shared memory, and
// the first PPB threads reduce their pixel's C4 segment.
// ---------------------------------------------------------------------------
__global__ void fused_bias_min_tanh_flat_kernel(const float4* __restrict__ y4,
                                                const float4* __restrict__ bias4,
                                                float* __restrict__ out,
                                                int C4, int PPB,
                                                long long total_pixels,
                                                long long total_f4) {
    extern __shared__ float4 smem4[];
    float4* bias_s = smem4;                                   // C4 float4
    float* red = reinterpret_cast<float*>(smem4 + C4);        // blockDim.x floats

    const int tid = threadIdx.x;

    // Stage bias once per block.
    for (int i = tid; i < C4; i += blockDim.x) {
        bias_s[i] = __ldg(&bias4[i]);
    }
    __syncthreads();

    const long long p0 = (long long)blockIdx.x * PPB;
    const long long f0 = p0 * C4;
    const int active = PPB * C4;

    if (tid < active) {
        const long long idx = f0 + tid;
        float r = INFINITY;
        if (idx < total_f4) {
            const int c4 = tid % C4;
            const float4 v = __ldg(&y4[idx]);
            const float4 b = bias_s[c4];
            r = fminf(fminf(v.x + b.x, v.y + b.y),
                      fminf(v.z + b.z, v.w + b.w));
        }
        red[tid] = r;
    }
    __syncthreads();

    // Segmented reduction: one thread per pixel.
    if (tid < PPB) {
        const long long p = p0 + tid;
        if (p < total_pixels) {
            float m = INFINITY;
            const float* seg = red + tid * C4;
            for (int j = 0; j < C4; ++j) {
                m = fminf(m, seg[j]);
            }
            out[p] = tanh2(m);
        }
    }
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
    TORCH_CHECK(C >= 4 && C % 4 == 0, "channel count must be a positive multiple of 4");

    const int C4 = C / 4;
    TORCH_CHECK(C4 <= 1024, "channel count too large for this kernel (C4 must be <= 1024)");

    const long long total_pixels = (long long)N * H * W;
    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total_pixels == 0) return out;

    const long long total_f4 = total_pixels * C4;

    // Pixels per block and threads per block.
    int PPB, threads;
    if (C4 <= BLOCK) {
        PPB = BLOCK / C4;
        threads = PPB * C4;
    } else {
        PPB = 1;
        threads = C4;
    }

    const long long blocks = (total_pixels + PPB - 1) / PPB;
    const size_t smem_bytes = (size_t)C4 * sizeof(float4) + (size_t)threads * sizeof(float);

    auto stream = at::cuda::getCurrentCUDAStream();

    fused_bias_min_tanh_flat_kernel<<<(unsigned int)blocks, threads, smem_bytes, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C4, PPB, total_pixels, total_f4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = """
torch::Tensor pad_nchw_to_nhwc_cuda(torch::Tensor x, int64_t Cpad);
torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias);
"""

_fused_ext = load_inline(
    name="fused_pad_layout_bias_min_tanh_ext_v8",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["pad_nchw_to_nhwc_cuda", "fused_bias_min_tanh_cl"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Conv2d with the input converted to a zero-padded NHWC buffer by a custom
    transpose+pad kernel (Cpad = roundup(Cin, 4)), so cuDNN consumes a
    channels-last view directly. A vectorized, coalesced custom kernel then
    computes min over channels of (conv + bias), followed by tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.in_channels = in_channels
        self.Cpad = (in_channels + 3) // 4 * 4
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        Cin = self.in_channels
        Cout = self.conv.out_channels
        kH, kW = self.conv.kernel_size
        Cpad = self.Cpad

        # Fused pass: NCHW fp32 -> zero-padded NHWC [N, H, W, Cpad].
        xp = _fused_ext.pad_nchw_to_nhwc_cuda(x.contiguous(), Cpad)

        # Zero-padded weight in NHWC layout [Cout, kH, kW, Cpad].
        w = self.conv.weight
        w_nhwc = torch.zeros(Cout, kH, kW, Cpad, device=w.device, dtype=w.dtype)
        w_nhwc[..., :Cin] = w.permute(0, 2, 3, 1)

        # Conv without bias; NHWC-backed views for both input and weight.
        y = F.conv2d(xp.permute(0, 3, 1, 2), w_nhwc.permute(0, 3, 1, 2), None)
        y = y.contiguous(memory_format=torch.channels_last)

        # Vectorized coalesced min over channels of (y + bias), then tanh(tanh(.)).
        return _fused_ext.fused_bias_min_tanh_cl(y, self.conv.bias.contiguous())
