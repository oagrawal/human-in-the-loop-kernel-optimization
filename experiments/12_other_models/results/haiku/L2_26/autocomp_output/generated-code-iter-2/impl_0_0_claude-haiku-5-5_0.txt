import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused ConvTranspose3d (output-stationary gather) + bias + residual add + HardSwish-multiply.
# out = t * hardswish(t), t = conv_transpose3d(x, w) + bias[c] + add_input
fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define MAX_TAPS 8

// Each thread computes one output voxel (n, od, oh, ow) for 8 consecutive output channels.
// Block: 32 (ow) x 8 (oh) threads. Grid: (oh_tiles * ow_tiles, N * Cout/8, Do).
// Weights for the block's 8 output channels are staged in shared memory as
// w_s[((ci * KCOUNT) + kidx) * 8 + j], so the inner loop reads 8 contiguous floats.
__global__ void __launch_bounds__(256)
conv_transpose3d_hardswish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ add_in,
    float* __restrict__ out,
    int Cin, int Di, int Hi, int Wi,
    int Cout, int Do, int Ho, int Wo,
    int KD, int KH, int KW, int S, int P,
    int woTiles)
{
    extern __shared__ float w_s[];

    const int KCOUNT = KD * KH * KW;
    const int co_tiles = Cout / 8;
    const int n   = blockIdx.y / co_tiles;
    const int co0 = (blockIdx.y % co_tiles) * 8;
    const int od  = blockIdx.z;
    const int ht  = blockIdx.x / woTiles;
    const int wt  = blockIdx.x % woTiles;

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthr = blockDim.x * blockDim.y;

    // Stage weights for this block's 8 output channels into shared memory.
    const int total_s = Cin * KCOUNT * 8;
    for (int idx = tid; idx < total_s; idx += nthr) {
        int j = idx & 7;
        int r = idx >> 3;
        int ci = r / KCOUNT;
        int kidx = r - ci * KCOUNT;
        w_s[idx] = w[((size_t)ci * Cout + co0 + j) * KCOUNT + kidx];
    }
    __syncthreads();

    const int oh = ht * 8 + threadIdx.y;
    const int ow = wt * 32 + threadIdx.x;
    if (oh >= Ho || ow >= Wo) return;

    // Per-dimension valid taps: t = o + P - k must be >= 0, divisible by S, and i = t / S < In.
    int kdl[MAX_TAPS], idl[MAX_TAPS], nd = 0;
    for (int kd = 0; kd < KD; ++kd) {
        int t = od + P - kd;
        if (t >= 0 && (t % S) == 0) {
            int id = t / S;
            if (id < Di) { kdl[nd] = kd; idl[nd] = id; ++nd; }
        }
    }
    int khl[MAX_TAPS], ihl[MAX_TAPS], nh = 0;
    for (int kh = 0; kh < KH; ++kh) {
        int t = oh + P - kh;
        if (t >= 0 && (t % S) == 0) {
            int ih = t / S;
            if (ih < Hi) { khl[nh] = kh; ihl[nh] = ih; ++nh; }
        }
    }
    int kwl[MAX_TAPS], iwl[MAX_TAPS], nw = 0;
    for (int kw = 0; kw < KW; ++kw) {
        int t = ow + P - kw;
        if (t >= 0 && (t % S) == 0) {
            int iw = t / S;
            if (iw < Wi) { kwl[nw] = kw; iwl[nw] = iw; ++nw; }
        }
    }

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    const int64_t in_plane = (int64_t)Di * Hi * Wi;
    for (int ci = 0; ci < Cin; ++ci) {
        const float* xc = x + ((size_t)n * Cin + ci) * in_plane;
        const float* wc = w_s + ci * KCOUNT * 8;
        for (int a = 0; a < nd; ++a) {
            int xa = idl[a] * Hi;
            for (int b = 0; b < nh; ++b) {
                int xb = (xa + ihl[b]) * Wi;
                for (int c = 0; c < nw; ++c) {
                    float xv = xc[xb + iwl[c]];
                    const float4* wp4 = reinterpret_cast<const float4*>(
                        wc + ((kdl[a] * KH + khl[b]) * KW + kwl[c]) * 8);
                    float4 w0 = wp4[0];
                    float4 w1 = wp4[1];
                    acc[0] = fmaf(xv, w0.x, acc[0]);
                    acc[1] = fmaf(xv, w0.y, acc[1]);
                    acc[2] = fmaf(xv, w0.z, acc[2]);
                    acc[3] = fmaf(xv, w0.w, acc[3]);
                    acc[4] = fmaf(xv, w1.x, acc[4]);
                    acc[5] = fmaf(xv, w1.y, acc[5]);
                    acc[6] = fmaf(xv, w1.z, acc[6]);
                    acc[7] = fmaf(xv, w1.w, acc[7]);
                }
            }
        }
    }

    // Epilogue: bias + residual add + hardswish-multiply, written directly in NCDHW order.
    const int64_t HoWo = (int64_t)Ho * Wo;
    const int64_t DoHoWo = (int64_t)Do * HoWo;
    const int64_t sp = (int64_t)od * HoWo + (int64_t)oh * Wo + ow;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int co = co0 + j;
        int64_t idx = ((int64_t)n * Cout + co) * DoHoWo + sp;
        float t = acc[j] + bias[co] + add_in[idx];
        float clamped = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
        float hs = t * clamped / 6.0f;
        out[idx] = t * hs;
    }
}

torch::Tensor conv_transpose3d_hardswish_cuda(torch::Tensor x,
                                              torch::Tensor w,
                                              torch::Tensor bias,
                                              torch::Tensor add_input,
                                              int64_t stride,
                                              int64_t padding,
                                              int64_t output_padding) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && bias.is_cuda() && add_input.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous() &&
                add_input.is_contiguous(), "all tensors must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && add_input.scalar_type() == torch::kFloat32,
                "all tensors must be float32");
    TORCH_CHECK(x.dim() == 5, "x must be 5D (N,Cin,D,H,W)");
    TORCH_CHECK(w.dim() == 5, "weight must be 5D (Cin,Cout,kD,kH,kW)");
    TORCH_CHECK(add_input.dim() == 5, "add_input must be 5D");
    TORCH_CHECK(stride > 0, "stride must be positive");

    const int64_t N = x.size(0);
    const int64_t Cin = x.size(1);
    const int64_t Di = x.size(2), Hi = x.size(3), Wi = x.size(4);
    TORCH_CHECK(w.size(0) == Cin, "weight Cin mismatch");
    const int64_t Cout = w.size(1);
    const int64_t KD = w.size(2), KH = w.size(3), KW = w.size(4);
    TORCH_CHECK(Cout % 8 == 0, "Cout must be divisible by 8");
    TORCH_CHECK(bias.numel() == Cout, "bias must have Cout elements");

    const int64_t Do = (Di - 1) * stride - 2 * padding + KD + output_padding;
    const int64_t Ho = (Hi - 1) * stride - 2 * padding + KH + output_padding;
    const int64_t Wo = (Wi - 1) * stride - 2 * padding + KW + output_padding;
    TORCH_CHECK(add_input.sizes() == c10::IntArrayRef({N, Cout, Do, Ho, Wo}),
                "add_input shape must match transposed-conv output shape");

    TORCH_CHECK((KD + stride - 1) / stride <= MAX_TAPS &&
                (KH + stride - 1) / stride <= MAX_TAPS &&
                (KW + stride - 1) / stride <= MAX_TAPS,
                "kernel too large for tap buffers");
    TORCH_CHECK(Do <= 65535, "Do too large for grid");

    const size_t smem_bytes = (size_t)Cin * KD * KH * KW * 8 * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "weight tile exceeds static shared memory limit");

    auto out = torch::empty({N, Cout, Do, Ho, Wo}, x.options());

    const int ohTiles = (int)((Ho + 7) / 8);
    const int woTiles = (int)((Wo + 31) / 32);
    dim3 grid(ohTiles * woTiles, (unsigned)(N * (Cout / 8)), (unsigned)Do);
    dim3 block(32, 8);

    auto stream = at::cuda::getCurrentCUDAStream();
    conv_transpose3d_hardswish_kernel<<<grid, block, smem_bytes, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)Cin, (int)Di, (int)Hi, (int)Wi,
        (int)Cout, (int)Do, (int)Ho, (int)Wo,
        (int)KD, (int)KH, (int)KW, (int)stride, (int)padding,
        woTiles);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor conv_transpose3d_hardswish_cuda(torch::Tensor x, torch::Tensor w, "
    "torch::Tensor bias, torch::Tensor add_input, int64_t stride, int64_t padding, "
    "int64_t output_padding);"
)

fused = load_inline(
    name="fused_convt3d_hardswish",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["conv_transpose3d_hardswish_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d -> add residual -> HardSwish-multiply.
    The transposed convolution and the entire elementwise epilogue run in one custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused = fused

    def forward(self, x, add_input):
        return self.fused.conv_transpose3d_hardswish_cuda(
            x.contiguous(),
            self.conv_transpose.weight.contiguous(),
            self.conv_transpose.bias.contiguous(),
            add_input.contiguous(),
            int(self.conv_transpose.stride[0]),
            int(self.conv_transpose.padding[0]),
            int(self.conv_transpose.output_padding[0]),
        )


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
    return [
        torch.rand(batch_size, in_channels, D, H, W).cuda(),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda(),
    ]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
