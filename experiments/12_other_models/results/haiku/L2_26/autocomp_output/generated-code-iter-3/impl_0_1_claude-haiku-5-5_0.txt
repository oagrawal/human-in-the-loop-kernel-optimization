import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue: out = t * hardswish(t), t = conv + bias[c] + add_in
# conv_nhwc is physically NDHWC (channels-last-3d), add_in/out are NCDHW contiguous.
# The kernel operates on a batch slice (N = conv.size(0)), so it can be launched once
# per batch chunk while the conv output for that chunk is still hot in L2.
fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

constexpr int TS = 32;   // spatial tile
constexpr int TC = 32;   // channel tile

__global__ void bias_hardswish_mul_tiled_kernel(
    const float* __restrict__ conv_nhwc,
    const float* __restrict__ add_in,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int C, int S) {
    __shared__ float tile[TS][TC + 1];  // +1 pad avoids bank conflicts

    const int s0 = blockIdx.x * TS;
    const int c0 = blockIdx.y * TC;
    const int n  = blockIdx.z;
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    const float* in_b = conv_nhwc + (size_t)n * S * C;

    // Coalesced read along channels (NDHWC is channel-fastest); store transposed into smem as [s][c].
    #pragma unroll
    for (int k = 0; k < TS; k += 8) {
        tile[ty + k][tx] = in_b[(size_t)(s0 + ty + k) * C + c0 + tx];
    }
    __syncthreads();

    // Coalesced read/write along spatial positions in NCDHW.
    const int s = s0 + tx;
    #pragma unroll
    for (int k = 0; k < TC; k += 8) {
        const int c = c0 + ty + k;
        const size_t idx = ((size_t)n * C + c) * S + s;
        const float t = tile[tx][ty + k] + bias[c] + add_in[idx];
        const float hs = t * fminf(fmaxf(t + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
        out[idx] = t * hs;
    }
}

torch::Tensor fused_bias_hardswish_mul_out_cuda(torch::Tensor conv,
                                                torch::Tensor add_input,
                                                torch::Tensor bias,
                                                torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "add_input must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(out.scalar_type() == torch::kFloat32, "out must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d (NDHWC physical layout)");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(add_input.sizes() == conv.sizes(), "add_input shape must match conv");
    TORCH_CHECK(out.sizes() == conv.sizes(), "out shape must match conv");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t D = conv.size(2);
    const int64_t H = conv.size(3);
    const int64_t W = conv.size(4);
    const int64_t S = D * H * W;

    TORCH_CHECK(S % TS == 0, "S = D*H*W must be divisible by 32");
    TORCH_CHECK(C % TC == 0, "C must be divisible by 32");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");

    dim3 grid((unsigned int)(S / TS), (unsigned int)(C / TC), (unsigned int)N);
    dim3 block(32, 8);

    auto stream = at::cuda::getCurrentCUDAStream();
    bias_hardswish_mul_tiled_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)C,
        (int)S);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_bias_hardswish_mul_out_cuda(torch::Tensor conv, "
    "torch::Tensor add_input, torch::Tensor bias, torch::Tensor out);"
)

fused = load_inline(
    name="fused_tiled_bias_hardswish_mul_chunked",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_bias_hardswish_mul_out_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

# Batch chunk size: conv output per chunk = 2*64*32768*4 B ~= 16.8 MB, fits in A100 L2.
CHUNK = 2


class ModelNew(nn.Module):
    """
    ConvTranspose3d (channels-last) -> add bias + residual -> HardSwish-multiply.
    The conv is executed in batch chunks, and each chunk's conv output is consumed
    immediately by the fused tiled epilogue kernel (NDHWC read, NCDHW write),
    so the intermediate conv tensor is reused while still resident in L2.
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
        cl = torch.channels_last_3d
        x = x.contiguous(memory_format=cl)
        weight = self.conv_transpose.weight.contiguous(memory_format=cl)
        add_input = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()

        N = x.size(0)
        out = torch.empty(add_input.shape, dtype=add_input.dtype,
                          device=add_input.device,
                          memory_format=torch.contiguous_format)

        for i0 in range(0, N, CHUNK):
            i1 = min(i0 + CHUNK, N)
            conv_i = F.conv_transpose3d(
                x[i0:i1],
                weight,
                None,
                self.conv_transpose.stride,
                self.conv_transpose.padding,
                self.conv_transpose.output_padding,
            )
            self.fused.fused_bias_hardswish_mul_out_cuda(
                conv_i, add_input[i0:i1], bias, out[i0:i1]
            )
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
    return [
        torch.rand(batch_size, in_channels, D, H, W).cuda(),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda(),
    ]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
