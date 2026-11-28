import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA sources:
#  1) nchw_to_nhwc_tile_kernel: tiled NCDHW -> NDHWC (channels-last-3d) layout copy
#     using float4 global accesses and a padded shared-memory transpose.
#  2) nhwc_to_nchw_epi_v4_kernel: fused epilogue t = conv + bias + add,
#     out = t * hardswish(t), reading NDHWC conv and writing contiguous NCDHW.
fused_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Input layout pass: NCDHW (contiguous, spatial-fastest) -> NDHWC (channel-fastest)
// Tile: 32 channels x 32 spatial, staged through shared memory.
// block = (8, 32) = 256 threads, grid = (ceil(S/32), ceil(C/32), N)
//
// Load phase (NCDHW): thread (tx, ty) loads float4 of x at channel c0+ty,
//                     spatial s0+4*tx..+3 -> tile[ty][4*tx+k].
// Store phase (NDHWC): thread (tx, ty) writes float4 of out at spatial s0+ty,
//                      channels c0+4*tx..+3, gathered from tile[4*tx+k][ty].
// ---------------------------------------------------------------------------
__global__ void nchw_to_nhwc_tile_kernel(const float* __restrict__ x,    // NCDHW
                                         float* __restrict__ out,        // NDHWC (channels-last-3d)
                                         int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [channel][spatial], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..31

    // ---- Load phase: vectorized read of NCDHW (spatial contiguous) ----
    {
        const int64_t c = c0 + ty;
        const int64_t s = s0 + 4 * tx;
        if (c < C && s < S) {
            const int64_t idx = (n * C + c) * S + s;
            const float4 v = __ldg(reinterpret_cast<const float4*>(x + idx));
            tile[ty][4 * tx + 0] = v.x;
            tile[ty][4 * tx + 1] = v.y;
            tile[ty][4 * tx + 2] = v.z;
            tile[ty][4 * tx + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- Store phase: vectorized write of NDHWC (channel contiguous) ----
    {
        const int64_t s = s0 + ty;
        const int64_t c = c0 + 4 * tx;
        if (s < S && c < C) {
            const int64_t oidx = (n * S + s) * C + c;
            float4 o;
            o.x = tile[4 * tx + 0][ty];
            o.y = tile[4 * tx + 1][ty];
            o.z = tile[4 * tx + 2][ty];
            o.w = tile[4 * tx + 3][ty];
            *reinterpret_cast<float4*>(out + oidx) = o;
        }
    }
}

torch::Tensor nchw_to_nhwc_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "float32 input required");
    TORCH_CHECK(x.dim() == 5, "input must be 5D (NCDHW)");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous (NCDHW)");

    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t D = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W = x.size(4);
    const int64_t S = D * H * W;

    TORCH_CHECK(C % 4 == 0, "C must be divisible by 4 for float4 access");
    TORCH_CHECK(S % 4 == 0, "S = D*H*W must be divisible by 4 for float4 access");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0, "input must be 16-byte aligned");

    // Output: same logical shape (N, C, D, H, W) with channels-last-3d strides.
    auto out = at::empty_strided(
        {N, C, D, H, W},
        {C * D * H * W, 1, H * W * C, W * C, C},
        x.options());
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out must be 16-byte aligned");

    dim3 block(8, 32);  // 256 threads
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    nchw_to_nhwc_tile_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        C, S);

    return out;
}

// ---------------------------------------------------------------------------
// Fused epilogue with 128-bit vectorized global accesses.
// Computes t = conv + bias[c] + add; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
// conv: NDHWC (channels-last) conv output, add/out: NCDHW contiguous.
// Tile: 32 spatial x 32 channels, staged through shared memory.
// block = (8, 32) = 256 threads, grid = (ceil(S/32), ceil(C/32), N)
// ---------------------------------------------------------------------------
__global__ void nhwc_to_nchw_epi_v4_kernel(const float* __restrict__ conv_nd,  // NDHWC
                                           const float* __restrict__ bias,
                                           const float* __restrict__ add,      // NCDHW
                                           float* __restrict__ out,            // NCDHW
                                           int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [spatial][channel], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..31

    // ---- Load phase: vectorized read of NDHWC conv (channels contiguous) ----
    {
        const int64_t s = s0 + ty;
        const int64_t c = c0 + 4 * tx;
        if (s < S && c < C) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                                   conv_nd + (n * S + s) * C + c));
            tile[ty][4 * tx + 0] = v.x;
            tile[ty][4 * tx + 1] = v.y;
            tile[ty][4 * tx + 2] = v.z;
            tile[ty][4 * tx + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- Store phase: vectorized read of add / write of out (spatial contiguous) ----
    {
        const int64_t c = c0 + ty;
        const int64_t s = s0 + 4 * tx;
        if (s < S && c < C) {
            const int64_t idx = (n * C + c) * S + s;
            const float b = __ldg(bias + c);
            const float4 a = __ldg(reinterpret_cast<const float4*>(add + idx));

            float ov[4];
            const float av[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float t = tile[4 * tx + k][ty] + b + av[k];
                const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
                ov[k] = t * t * r * (1.0f / 6.0f);
            }
            float4 o;
            o.x = ov[0];
            o.y = ov[1];
            o.z = ov[2];
            o.w = ov[3];
            *reinterpret_cast<float4*>(out + idx) = o;
        }
    }
}

torch::Tensor fused_nhwc_epi_v4_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "conv and add must be 5D (NCDHW)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d contiguous (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t D = conv.size(2);
    const int64_t H = conv.size(3);
    const int64_t W = conv.size(4);
    const int64_t S = D * H * W;

    TORCH_CHECK(bias.numel() == C, "bias must have C_out elements");
    TORCH_CHECK(C % 4 == 0, "C must be divisible by 4 for float4 access");
    TORCH_CHECK(S % 4 == 0, "S = D*H*W must be divisible by 4 for float4 access");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16) == 0, "conv must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(add.data_ptr()) % 16) == 0, "add must be 16-byte aligned");

    auto out = torch::empty(conv.sizes(), conv.options());  // contiguous NCDHW
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out must be 16-byte aligned");

    dim3 block(8, 32);  // 256 threads
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    nhwc_to_nchw_epi_v4_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        C, S);

    return out;
}
"""

fused_cpp_src = (
    "torch::Tensor nchw_to_nhwc_cuda(torch::Tensor x);\n"
    "torch::Tensor fused_nhwc_epi_v4_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"
)

fused_ext = load_inline(
    name="fused_nhwc_epi_v4_layout_ext",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_cuda_src,
    functions=["nchw_to_nhwc_cuda", "fused_nhwc_epi_v4_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d fed by a custom tiled NCDHW->NDHWC input layout kernel so cuDNN
    produces an NDHWC conv output, followed by a fused, vectorized (float4)
    shared-memory-transpose epilogue: t = conv + bias + add -> t * hardswish(t),
    writing a contiguous NCDHW result.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = fused_ext.nchw_to_nhwc_cuda(x.contiguous())
        conv = F.conv_transpose3d(x_cl, self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op when cuDNN returns NDHWC
        return fused_ext.fused_nhwc_epi_v4_cuda(conv,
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
