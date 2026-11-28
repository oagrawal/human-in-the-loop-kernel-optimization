import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Sub-pixel (phase-decomposed) epilogue for ConvTranspose3d(k=3, s=2, p=1, op=1).
#
# The stride-2 transposed conv is rewritten as a stride-1 forward conv with a
# 2x2x2 kernel and 8 output phases (512 output channels, 64 per phase). Taps a
# phase does not use are zero weights. The conv output is NDHWC with
# channel index p*64 + c, where p = (rd*2+rh)*2+rw is the output parity.
#
# This kernel computes  t = conv[phase, c] + bias[c] + add ;  out = t * hardswish(t)
# and writes a contiguous NCDHW result.
#
# Block = one output row (fixed n, od, oh) of 32 contiguous ow values, 64 channels.
# Block index bits: rh, rd, jh(16), jd(16), n. The 4 blocks that share an input cell
# (jd, jh) are adjacent in the grid, so they reuse the same conv cells via L2.
# conv data for the block: 16 input cells (jw) x 2 phases x 64 channels, staged in smem.
phase_epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// tile row stride 132 floats (multiple of 4 -> float4 smem stores stay aligned,
// and the stride spreads the strided ow reads over banks).
__global__ void __launch_bounds__(256)
phase_epilogue_kernel(const float* __restrict__ conv,   // NDHWC: [N][16][16][16][512]
                      const float* __restrict__ bias,   // [64]
                      const float* __restrict__ add,    // NCDHW: [N][64][32][32][32]
                      float* __restrict__ out) {        // NCDHW: [N][64][32][32][32]
    __shared__ __align__(16) float tile[16][132];

    const int b  = blockIdx.x;
    const int rh = b & 1;
    const int rd = (b >> 1) & 1;
    const int jh = (b >> 2) & 15;
    const int jd = (b >> 6) & 15;
    const int n  = b >> 10;

    const int od = 2 * jd + rd;
    const int oh = 2 * jh + rh;
    const int p0 = (rd * 2 + rh) * 2;   // phase index for rw = 0; rw = 1 is p0 + 1
    const int tid = threadIdx.x;

    // ---- Prefetch add and bias (coalesced float4 along ow) ----
    float4 a_reg[2];
    float  b_reg[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + k * 256;     // 0..511
        const int c = u >> 3;            // 0..63
        const int q = u & 7;             // ow = 4q .. 4q+3
        const size_t idx = (((size_t)n * 64 + c) * 32 + od) * 1024 + (size_t)oh * 32 + 4 * q;
        a_reg[k] = __ldg(reinterpret_cast<const float4*>(add + idx));
        b_reg[k] = __ldg(bias + c);
    }

    // ---- Load conv cells (jw = 0..15), each contributing 128 contiguous floats ----
    const float* conv_base = conv + (((size_t)n * 16 + jd) * 16 + jh) * 16 * 512;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int v  = tid + k * 256;    // 0..511
        const int jw = v >> 5;           // 0..15
        const int f4 = v & 31;           // 0..31 (4 floats each)
        const float4 val = __ldg(reinterpret_cast<const float4*>(
                                 conv_base + jw * 512 + p0 * 64 + f4 * 4));
        *reinterpret_cast<float4*>(&tile[jw][f4 * 4]) = val;
    }
    __syncthreads();

    // ---- Compute and store (ow = 4q+m: jw = 2q + (m>>1), rw = m&1) ----
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = tid + k * 256;
        const int c = u >> 3;
        const int q = u & 7;
        const size_t idx = (((size_t)n * 64 + c) * 32 + od) * 1024 + (size_t)oh * 32 + 4 * q;

        const float av[4] = {a_reg[k].x, a_reg[k].y, a_reg[k].z, a_reg[k].w};
        float ov[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int jw = 2 * q + (m >> 1);
            const int rw = m & 1;
            const float cv = tile[jw][rw * 64 + c];
            const float t = cv + b_reg[k] + av[m];
            const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
            ov[m] = t * t * r * (1.0f / 6.0f);
        }
        float4 o;
        o.x = ov[0];
        o.y = ov[1];
        o.z = ov[2];
        o.w = ov[3];
        *reinterpret_cast<float4*>(out + idx) = o;
    }
}

torch::Tensor phase_epilogue_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "conv and add must be 5D");
    TORCH_CHECK(conv.size(0) == add.size(0), "batch mismatch");
    TORCH_CHECK(conv.size(1) == 512 && conv.size(2) == 16 && conv.size(3) == 16 && conv.size(4) == 16,
                "conv must be [N,512,16,16,16]");
    TORCH_CHECK(add.size(1) == 64 && add.size(2) == 32 && add.size(3) == 32 && add.size(4) == 32,
                "add must be [N,64,32,32,32]");
    TORCH_CHECK(bias.numel() == 64, "bias must have 64 elements");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d (NDHWC) contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16) == 0, "conv must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(add.data_ptr()) % 16) == 0, "add must be 16-byte aligned");

    const int64_t N = add.size(0);
    auto out = torch::empty(add.sizes(), add.options());   // contiguous NCDHW
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out must be 16-byte aligned");

    dim3 grid((unsigned)(N * 1024));
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    phase_epilogue_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>());

    return out;
}
"""

phase_epi_cpp_src = (
    "torch::Tensor phase_epilogue_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"
)

phase_ext = load_inline(
    name="phase_epilogue_ext",
    cpp_sources=phase_epi_cpp_src,
    cuda_sources=phase_epi_cuda_src,
    functions=["phase_epilogue_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d(k=3, s=2, p=1, op=1) rewritten as a sub-pixel stride-1 forward conv:
      - input is padded by one zero voxel per spatial dim and laid out channels-last-3d,
      - weights are scattered into a 2x2x2 kernel with 8 output phases (512 channels),
        unused taps are zero,
      - one cuDNN fprop implicit GEMM produces the phase-expanded conv (NDHWC),
      - a fused, vectorized epilogue interleaves phases back to NCDHW and computes
        t = conv + bias + add ; out = t * hardswish(t).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        assert kernel_size == 3 and stride == 2 and padding == 1 and output_padding == 1, \
            "phase decomposition is specialized for k=3, s=2, p=1, op=1"
        torch.backends.cudnn.benchmark = True
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

        # Tap map per output parity: for parity 0 (even output) use kernel tap 1 at a=0
        # and a sentinel (index 3, zero-padded weight) at a=1; for parity 1 use taps
        # 2 (a=0) and 0 (a=1).
        tap = [[1, 3], [2, 0]]
        phases = [(rd, rh, rw) for rd in (0, 1) for rh in (0, 1) for rw in (0, 1)]
        kd = torch.tensor([tap[rd] for rd, _, _ in phases], dtype=torch.long).view(8, 2, 1, 1)
        kh = torch.tensor([tap[rh] for _, rh, _ in phases], dtype=torch.long).view(8, 1, 2, 1)
        kw = torch.tensor([tap[rw] for _, _, rw in phases], dtype=torch.long).view(8, 1, 1, 2)
        self.register_buffer("kd_idx", kd, persistent=False)
        self.register_buffer("kh_idx", kh, persistent=False)
        self.register_buffer("kw_idx", kw, persistent=False)

    def forward(self, x, add_input):
        N, Cin = x.shape[0], x.shape[1]
        Cout = self.conv_transpose.weight.shape[1]

        # Input: NCDHW -> NDHWC with one zero voxel appended on D, H, W (17^3 spatial).
        x_pad = x.new_zeros(N, 17, 17, 17, Cin)
        x_pad[:, :16, :16, :16, :] = x.permute(0, 2, 3, 4, 1)
        x_pad_cl = x_pad.permute(0, 4, 1, 2, 3)  # logical NCDHW, channels-last-3d strides

        # Phase-expanded weight: [512, Cin, 2, 2, 2], oc = p*64 + co.
        W = self.conv_transpose.weight  # (Cin, Cout, 3, 3, 3)
        W_ext = F.pad(W, (0, 1, 0, 1, 0, 1))              # index 3 is a zero sentinel
        Wp = W_ext.permute(2, 3, 4, 0, 1)                 # (4,4,4,Cin,Cout)
        R = Wp[self.kd_idx, self.kh_idx, self.kw_idx]     # (8,2,2,2,Cin,Cout)
        W_big = R.permute(0, 5, 4, 1, 2, 3).reshape(8 * Cout, Cin, 2, 2, 2)
        W_big = W_big.contiguous(memory_format=torch.channels_last_3d)

        # Stride-1 forward conv (cuDNN fprop, NDHWC output), no bias here.
        conv = F.conv3d(x_pad_cl, W_big, None)
        conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op if already NDHWC

        return phase_ext.phase_epilogue_cuda(conv,
                                             add_input.contiguous(),
                                             self.conv_transpose.bias.contiguous())


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)


def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
