import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue: reads the NDHWC (channels-last) conv output, transposes each
# 32x32 (spatial x channel) tile through shared memory, and writes NCDHW output.
# Computes t = conv + bias[c] + add; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

// grid = (ceil(S/32), ceil(C/32), N), block = (32, 8), S = D*H*W
__global__ void nhwc_to_nchw_epi_kernel(const float* __restrict__ conv_nd,  // NDHWC
                                        const float* __restrict__ bias,
                                        const float* __restrict__ add,      // NCDHW
                                        float* __restrict__ out,            // NCDHW
                                        int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [spatial][channel], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Load: threads along channels (contiguous in NDHWC)
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int64_t s = s0 + ty + j;
        int64_t c = c0 + tx;
        if (s < S && c < C) {
            tile[ty + j][tx] = conv_nd[(n * S + s) * C + c];
        }
    }
    __syncthreads();

    // Store: threads along spatial (contiguous in NCDHW)
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int64_t c = c0 + ty + j;
        int64_t s = s0 + tx;
        if (s < S && c < C) {
            int64_t idx = (n * C + c) * S + s;
            float t = tile[tx][ty + j] + __ldg(bias + c) + add[idx];
            float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
            out[idx] = t * t * r * (1.0f / 6.0f);
        }
    }
}

torch::Tensor fused_nhwc_epi_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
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

    auto out = torch::empty(conv.sizes(), conv.options());  // contiguous NCDHW

    dim3 block(32, 8);
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    nhwc_to_nchw_epi_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        C, S);

    return out;
}
"""

epi_cpp_src = "torch::Tensor fused_nhwc_epi_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_nhwc_epi_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["fused_nhwc_epi_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d with channels-last input so cuDNN produces an NDHWC conv output,
    followed by a fused shared-memory-transpose epilogue:
    t = conv + bias + add -> t * hardswish(t), writing a contiguous NCDHW result.
    cuDNN autotuning is enabled so the dgrad/implicit-GEMM algorithm is selected
    for this exact shape and layout on the first forward call.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Global cuDNN settings: benchmark candidate algorithms and cache the fastest.
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x_cl, self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op when cuDNN returns NDHWC
        return fused_ext.fused_nhwc_epi_cuda(conv,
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
