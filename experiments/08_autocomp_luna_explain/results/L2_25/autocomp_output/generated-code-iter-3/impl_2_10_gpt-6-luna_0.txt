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

__global__ void fused_bias_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int height,
    int width,
    int64_t total_pixels) {

    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    const int64_t spatial = static_cast<int64_t>(height) * width;
    const int64_t n = idx / spatial;
    const int64_t pixel = idx % spatial;
    const int64_t base = n * channels * spatial + pixel;

    float minimum = input[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            input[base + static_cast<int64_t>(c) * spatial] + bias[c];
        if (isnan(value) || value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(input.is_contiguous() && bias.is_contiguous(),
                "input and bias must be contiguous");

    const int n = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int64_t total_pixels = static_cast<int64_t>(n) * height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_pixels + threads - 1) / threads);
    fused_bias_min_tanh_kernel<<<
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
    name="fused_bias_min_tanh_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        # Allow cuDNN to use TF32 Tensor Core convolution where supported.
        torch.backends.cudnn.allow_tf32 = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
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
