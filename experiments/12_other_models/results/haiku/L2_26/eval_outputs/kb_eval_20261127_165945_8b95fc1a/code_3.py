import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused post-convolution kernel:
#   conv (channels-last / NDHWC in memory), add_input (NCDHW), bias (C)
#   t   = conv + bias[c] + add_input
#   out = t * hardswish(t) = t * (t * clamp(t + 3, 0, 6) / 6)
# The kernel stages a (32 spatial x 64 channel) tile in shared memory so that
# both the NDHWC read and the NCDHW read/write are coalesced, and the channel
# index is fixed per tile (no 64-bit division/modulo per element).

fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define TILE_C 64
#define TILE_S 32
#define THREADS 256
#define ELEMS_PER_THREAD ((TILE_C * TILE_S) / THREADS)

__global__ void __launch_bounds__(THREADS)
fused_tiled_bias_hardswish_mul_kernel(
    const float* __restrict__ conv,       // NDHWC in memory: index = (n*S + s)*C + c
    const float* __restrict__ add_input,  // NCDHW contiguous: index = (n*C + c)*S + s
    const float* __restrict__ bias,       // C
    float* __restrict__ out,              // NCDHW contiguous
    int C,
    int S) {
    __shared__ float tile[TILE_S][TILE_C + 1];  // +1 pad avoids bank conflicts

    const int n  = blockIdx.x;
    const int c0 = blockIdx.y * TILE_C;
    const int s0 = blockIdx.z * TILE_S;
    const int tid = threadIdx.x;

    const int64_t conv_base = (int64_t)n * S * C;

    // Load phase: consecutive threads read consecutive channels (coalesced, NDHWC).
    #pragma unroll
    for (int k = 0; k < ELEMS_PER_THREAD; ++k) {
        const int idx = tid + k * THREADS;
        const int sl = idx / TILE_C;
        const int cl = idx % TILE_C;
        const int s = s0 + sl;
        const int c = c0 + cl;
        float v = 0.0f;
        if (s < S && c < C) {
            v = conv[conv_base + (int64_t)s * C + c];
        }
        tile[sl][cl] = v;
    }
    __syncthreads();

    // Compute phase: consecutive threads walk spatial positions (coalesced, NCDHW).
    #pragma unroll
    for (int k = 0; k < ELEMS_PER_THREAD; ++k) {
        const int idx = tid + k * THREADS;
        const int sl = idx % TILE_S;
        const int cl = idx / TILE_S;
        const int s = s0 + sl;
        const int c = c0 + cl;
        if (s < S && c < C) {
            const int64_t off = ((int64_t)n * C + c) * S + s;
            const float t = tile[sl][cl] + bias[c] + add_input[off];
            const float clamped = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
            const float hs = t * clamped / 6.0f;
            out[off] = t * hs;
        }
    }
}

torch::Tensor fused_bias_hardswish_mul_cuda(torch::Tensor conv,
                                            torch::Tensor add_input,
                                            torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "add_input must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (N,C,D,H,W)");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last 3D (NDHWC layout)");
    TORCH_CHECK(add_input.sizes() == conv.sizes(), "add_input shape must match conv");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have out_channels elements");

    // Output is NCDHW contiguous (same layout as add_input).
    auto out = torch::empty(conv.sizes(), conv.options());

    dim3 grid((unsigned int)N,
              (unsigned int)((C + TILE_C - 1) / TILE_C),
              (unsigned int)((S + TILE_S - 1) / TILE_S));
    dim3 block(THREADS);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_tiled_bias_hardswish_mul_kernel<<<grid, block, 0, stream>>>(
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
    "torch::Tensor fused_bias_hardswish_mul_cuda(torch::Tensor conv, "
    "torch::Tensor add_input, torch::Tensor bias);"
)

fused = load_inline(
    name="fused_bias_hardswish_mul_tiled",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_bias_hardswish_mul_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d -> add bias -> add residual -> HardSwish-multiply.
    The NHWC->NCHW layout round-trip and the elementwise chain are handled by
    one tiled custom CUDA kernel that reads the channels-last conv output directly.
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
        # Channels-last input so cuDNN produces a channels-last output.
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_cl,
            self.conv_transpose.weight,
            None,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
        )
        # Enforce channels-last layout for the fused kernel (no-op if cuDNN honors it).
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        add_input = add_input.contiguous()
        # Total per-channel bias: conv transpose bias plus the model's bias parameter.
        bias = (self.conv_transpose.bias + self.bias.reshape(-1)).contiguous()
        return self.fused.fused_bias_hardswish_mul_cuda(conv, add_input, bias)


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
