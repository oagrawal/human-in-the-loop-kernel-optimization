import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

// t = (conv + bias) + add; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float c, float a, float b) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Tiled epilogue:
//   conv : NDHWC (channels-last) layout, shape [N, D, H, W, C] in memory
//   add  : NCDHW (contiguous),          shape [N, C, S]    with S = D*H*W
//   out  : NCDHW (contiguous)
// Grid: (S/32, N). Block: 256 threads. Dynamic smem: C * 33 floats.
// smem[c*33 + s] holds conv[n, s0+s, c]; the +1 pad (33) avoids bank conflicts
// in both the transposed write (phase 1) and the strided read (phase 2).
__global__ void tile_epi_kernel(const float* __restrict__ conv,
                                const float* __restrict__ add,
                                const float* __restrict__ bias,
                                float* __restrict__ out,
                                int C, int S) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int s0 = blockIdx.x * 32;
    const int n = blockIdx.y;
    const int total = 32 * C;

    // Phase 1: coalesced read along channels (NDHWC), transposed store into smem.
    const float* cin = conv + ((int64_t)n * S + s0) * C;
    for (int idx = tid; idx < total; idx += nthreads) {
        int c = idx % C;
        int s = idx / C;
        smem[c * 33 + s] = cin[(int64_t)s * C + c];
    }
    __syncthreads();

    // Phase 2: coalesced along spatial dim for add/out (NCDHW).
    for (int idx = tid; idx < total; idx += nthreads) {
        int s = idx & 31;
        int c = idx >> 5;
        int64_t off = ((int64_t)n * C + c) * S + s0 + s;
        out[off] = epi(smem[c * 33 + s], add[off], bias[c]);
    }
}

torch::Tensor fused_tile_epi(torch::Tensor conv, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "5D inputs required");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    // Ensure the conv output is in channels-last-3d (NDHWC) memory order.
    // This is a no-op when cuDNN already produced channels-last output.
    torch::Tensor conv_cl = conv.contiguous(at::MemoryFormat::ChannelsLast3d);

    const int64_t N = add.size(0);
    const int64_t C = add.size(1);
    const int64_t S = add.size(2) * add.size(3) * add.size(4);
    TORCH_CHECK(S % 32 == 0, "D*H*W must be divisible by 32");
    TORCH_CHECK(bias.numel() == C, "bias must have numel == out_channels");

    const size_t smem_bytes = (size_t)C * 33 * sizeof(float);
    TORCH_CHECK(smem_bytes <= 48 * 1024, "shared memory tile too large for out_channels");

    auto out = torch::empty_like(add);  // contiguous NCDHW

    const int threads = 256;
    dim3 grid((unsigned)(S / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    tile_epi_kernel<<<grid, threads, smem_bytes, stream>>>(
        conv_cl.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C, (int)S);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_tile_epi(torch::Tensor conv, torch::Tensor bias, "
           "torch::Tensor add);")

fused_ext = load_inline(
    name="fused_tile_epi_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_tile_epi"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed in channels-last (NDHWC) so cuDNN's output needs no
    layout conversion, followed by a single shared-memory tiled kernel that
    applies bias, residual add, and x * hardswish(x) while writing NCDHW output.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        w_cl = self.conv_transpose.weight.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x_cl, w_cl, None,
                                  stride=self.conv_transpose.stride,
                                  padding=self.conv_transpose.padding,
                                  output_padding=self.conv_transpose.output_padding)
        return fused_ext.fused_tile_epi(conv,
                                        self.conv_transpose.bias.contiguous(),
                                        add_input.contiguous())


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
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
