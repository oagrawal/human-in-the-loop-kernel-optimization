import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

// t = conv + bias[c] + add ; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float cb, float a) {
    float t = cb + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Tiled epilogue: conv is NDHWC (channels-last-3d), add/out are NCDHW.
// Each block handles a 32 (spatial) x 32 (channel) tile of one batch element.
// Load phase reads NDHWC coalesced along channels, store into shared memory.
// Compute phase reads shared memory transposed and writes NCDHW coalesced along spatial.
__global__ void tiled_bias_add_hardswish_mul_kernel(const float* __restrict__ conv_nhwc,
                                                    const float* __restrict__ bias,
                                                    const float* __restrict__ add,
                                                    float* __restrict__ out,
                                                    int S, int C) {
    __shared__ float tile[32][33];

    const int n  = blockIdx.z;
    const int c0 = blockIdx.y * 32;
    const int s0 = blockIdx.x * 32;
    const int t  = threadIdx.x;
    const int lx = t & 31;     // lane-in-tile (channel for load, spatial for compute)
    const int ly = t >> 5;     // 0..7

    // Load phase: conv NDHWC index = (n*S + s) * C + c
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int sl = ly + 8 * k;
        int64_t src = ((int64_t)n * S + s0 + sl) * C + c0 + lx;
        tile[sl][lx] = conv_nhwc[src];
    }

    // Prefetch add values (NCDHW) for the compute phase to overlap latency
    float av[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int cl = ly + 8 * k;
        int sl = lx;
        int64_t dst = ((int64_t)n * C + c0 + cl) * S + s0 + sl;
        av[k] = add[dst];
    }

    __syncthreads();

    // Compute phase: out NCDHW index = (n*C + c) * S + s
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int cl = ly + 8 * k;
        int sl = lx;
        int c = c0 + cl;
        int64_t dst = ((int64_t)n * C + c) * S + s0 + sl;
        float cb = tile[sl][cl] + __ldg(bias + c);
        out[dst] = epi(cb, av[k]);
    }
}

torch::Tensor fused_bias_add_hardswish_mul_nhwc(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "conv and add must be 5D (NCDHW)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d (NDHWC) contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C_out elements");
    TORCH_CHECK(S % 32 == 0, "D*H*W must be a multiple of 32");
    TORCH_CHECK(C % 32 == 0, "C_out must be a multiple of 32");

    auto out = torch::empty(add.sizes(), add.options(), at::MemoryFormat::Contiguous);

    dim3 grid((unsigned)(S / 32), (unsigned)(C / 32), (unsigned)N);
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    tiled_bias_add_hardswish_mul_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)S, (int)C);

    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_add_hardswish_mul_nhwc(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_mul_nhwc"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (channels-last-3d output so no layout transpose is needed),
    followed by a tiled fused epilogue: t = conv + bias + add -> t * hardswish(t),
    which reads NDHWC conv and writes NCDHW output in a single pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x_cl, self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        return fused_ext.fused_bias_add_hardswish_mul_nhwc(conv,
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
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
