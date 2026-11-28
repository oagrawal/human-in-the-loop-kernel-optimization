import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

// out = t * hardswish(t), where t = conv + bias[c] + add_input, in NCDHW layout.
__global__ void fused_bias_hardswish_mul_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add_input,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t DHW,
    int64_t C) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        int64_t c = (i / DHW) % C;
        float t = conv[i] + bias[c] + add_input[i];
        float clamped = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
        float hs = t * clamped / 6.0f;
        out[i] = t * hs;
    }
}

torch::Tensor fused_bias_hardswish_mul_cuda(torch::Tensor conv,
                                            torch::Tensor add_input,
                                            torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "add_input must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (N,C,D,H,W)");
    TORCH_CHECK(add_input.sizes() == conv.sizes(), "add_input shape must match conv");

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t total = conv.numel();
    int64_t DHW = total / (N * C);
    TORCH_CHECK(bias.numel() == C, "bias must have out_channels elements");

    auto out = torch::empty_like(conv);

    const int threads = 256;
    int64_t blocks64 = (total + threads - 1) / threads;
    int64_t max_blocks = 65535LL * 16;
    int blocks = (int)(blocks64 < max_blocks ? blocks64 : max_blocks);
    if (blocks < 1) blocks = 1;

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_bias_hardswish_mul_kernel<<<blocks, threads, 0, stream>>>(
        conv.data_ptr<float>(),
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        DHW,
        C);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_bias_hardswish_mul_cuda(torch::Tensor conv, "
    "torch::Tensor add_input, torch::Tensor bias);"
)

fused = load_inline(
    name="fused_bias_hardswish_mul",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_bias_hardswish_mul_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d -> add residual -> HardSwish-multiply, with the
    post-convolution elementwise chain fused into one custom CUDA kernel.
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
        # Conv without its bias; the conv bias is added inside the fused kernel.
        x = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            None,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
        )
        x = x.contiguous()
        add_input = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        return self.fused.fused_bias_hardswish_mul_cuda(x, add_input, bias)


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
