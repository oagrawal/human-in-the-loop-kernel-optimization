import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias);

torch::Tensor fused_reduce(torch::Tensor input, torch::Tensor bias) {
    return fused_reduce_cuda(input, bias);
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
    int64_t height,
    int64_t width,
    int64_t total_pixels) {

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= total_pixels) {
        return;
    }

    const int64_t spatial_size = height * width;
    const int64_t n = pixel / spatial_size;
    const int64_t spatial = pixel - n * spatial_size;

    float minimum = CUDART_INF_F;
    int has_nan = 0;

    // Adjacent threads read adjacent spatial positions from each channel plane.
    for (int c = 0; c < channels; ++c) {
        const int64_t offset =
            (n * channels + c) * spatial_size + spatial;
        const float value = input[offset] + bias[c];
        if (isnan(value)) {
            has_nan = 1;
        } else {
            minimum = fminf(minimum, value);
        }
    }

    const float value = has_nan ? CUDART_NAN_F : minimum;
    output[pixel] = tanhf(tanhf(value));
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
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
    const int64_t total_pixels = n * height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());
    if (total_pixels == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        (total_pixels + threads - 1) / threads);

    fused_bias_min_tanh_nchw_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        height,
        width,
        total_pixels
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_nchw_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce"],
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
        return _EXT.fused_reduce(y, self.conv.bias)
