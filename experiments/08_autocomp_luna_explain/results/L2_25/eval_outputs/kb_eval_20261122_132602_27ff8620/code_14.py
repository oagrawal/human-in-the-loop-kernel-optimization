import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_reduce_nchw_cuda(torch::Tensor input, torch::Tensor bias);

torch::Tensor fused_reduce_nchw(torch::Tensor input, torch::Tensor bias) {
    return fused_reduce_nchw_cuda(input, bias);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_bias_min_tanh_nchw_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t spatial_size) {
    const int64_t pos =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t batch = blockIdx.y;

    if (pos >= spatial_size) {
        return;
    }

    float minimum = CUDART_INF_F;
    bool has_nan = false;

    // Adjacent threads read adjacent spatial positions in each NCHW channel plane.
    for (int c = 0; c < channels; ++c) {
        const int64_t offset =
            (batch * channels + c) * spatial_size + pos;
        const float value = input[offset] + bias[c];

        if (isnan(value)) {
            has_nan = true;
        } else {
            minimum = fminf(minimum, value);
        }
    }

    const float reduced = has_nan ? CUDART_NAN_F : minimum;
    output[batch * spatial_size + pos] = tanhf(tanhf(reduced));
}

torch::Tensor fused_reduce_nchw_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(input.is_contiguous(),
                "input must be contiguous in NCHW format");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");

    const int64_t n = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t spatial_size = height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());

    if (n == 0 || spatial_size == 0) {
        return output;
    }

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + threads - 1) / threads),
        static_cast<unsigned int>(n));

    fused_bias_min_tanh_nchw_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_nchw_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce_nchw"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _EXT.fused_reduce_nchw(y, self.conv.bias)
