import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Batch-chunked fused epilogue.
# For a chunk of nc samples, conv (NDHWC, channels-last-3d) is read and the result
#   t = conv + bias[c] + add ;  out = t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
# is written to a contiguous NCDHW slice of a preallocated output buffer.
# Each chunk's conv intermediate (CHUNK * 8 MB) is small enough to remain L2-resident.
#
# Tile: 32 spatial x 32 channels, staged through shared memory.
# block = (8, 32) = 256 threads, grid = (ceil(S/32), ceil(C/32), nc)
#
# Load phase (NDHWC): thread (tx, ty) loads float4 of channels c0+4*tx..+3 at spatial s0+ty.
# Store phase (NCDHW): thread (tx, ty) handles channel c0+ty, spatial s0+4*tx..+3,
#                      reads float4 of add, writes float4 of out.
epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void nhwc_to_nchw_epi_v4_kernel(const float* __restrict__ conv_nd,  // NDHWC (chunk)
                                           const float* __restrict__ bias,
                                           const float* __restrict__ add,      // NCDHW (chunk)
                                           float* __restrict__ out,            // NCDHW (chunk)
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

void fused_nhwc_epi_chunk_cuda(torch::Tensor conv, torch::Tensor add,
                               torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5,
                "conv, add and out must be 5D (NCDHW)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch between conv and add");
    TORCH_CHECK(conv.sizes() == out.sizes(), "shape mismatch between conv and out");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d contiguous (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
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
}
"""

epi_cpp_src = ("void fused_nhwc_epi_chunk_cuda(torch::Tensor conv, torch::Tensor add, "
               "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_nhwc_epi_chunk_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["fused_nhwc_epi_chunk_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

# Number of batch samples processed per conv+epilogue pair.
# 2 samples -> 16 MB conv intermediate per chunk (L2-resident on A100 40 MB L2).
CHUNK = 2


class ModelNew(nn.Module):
    """
    ConvTranspose3d with channels-last input so cuDNN produces an NDHWC conv output.
    The batch is processed in chunks: each chunk's conv output is produced and immediately
    consumed by a fused, vectorized (float4) shared-memory-transpose epilogue:
    t = conv + bias + add -> t * hardswish(t), written into a preallocated NCDHW output.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        add_c = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        weight = self.conv_transpose.weight
        out = torch.empty_like(add_c)

        N = x_cl.size(0)
        for n0 in range(0, N, CHUNK):
            nc = min(CHUNK, N - n0)
            conv = F.conv_transpose3d(x_cl.narrow(0, n0, nc), weight, None,
                                      self.conv_transpose.stride, self.conv_transpose.padding,
                                      self.conv_transpose.output_padding)
            conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op when cuDNN returns NDHWC
            fused_ext.fused_nhwc_epi_chunk_cuda(conv,
                                                add_c.narrow(0, n0, nc),
                                                bias,
                                                out.narrow(0, n0, nc))
        return out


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
