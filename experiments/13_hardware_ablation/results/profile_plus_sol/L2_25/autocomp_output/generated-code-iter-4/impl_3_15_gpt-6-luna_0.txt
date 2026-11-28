import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_postprocess_cpp = r"""
torch::Tensor postprocess_cuda(torch::Tensor conv_out, torch::Tensor bias);
"""

_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void postprocess_channels_last_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int total,
    int channels) {
    const int lane = threadIdx.x & 31;
    const int pixel = blockIdx.x * 4 + threadIdx.x / 32;

    if (pixel >= total) {
        return;
    }

    float local_min = CUDART_INF_F;
    int has_nan = 0;

    for (int c = lane; c < channels; c += 32) {
        const float val = conv_out[pixel * channels + c] + bias[c];
        if (isnan(val)) {
            has_nan = 1;
        } else if (val < local_min) {
            local_min = val;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(0xffffffff, local_min, offset);
        const int other_nan = __shfl_down_sync(0xffffffff, has_nan, offset);

        if (other_min < local_min) {
            local_min = other_min;
        }
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float min_val = has_nan ? nanf("") : local_min;
        out[pixel] = tanhf(tanhf(min_val));
    }
}

torch::Tensor postprocess_cuda(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat,
                "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(conv_out.stride(1) == 1,
                "conv_out must use channels-last layout");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int batch = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    const int total = batch * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv_out.options());

    constexpr int threads = 128;
    const int blocks = (total + 3) / 4;
    postprocess_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            channels);

    return out;
}
"""

_postprocess = load_inline(
    name="conv_min_double_tanh_channels_last",
    cpp_sources=_postprocess_cpp,
    cuda_sources=_postprocess_cuda,
    functions=["postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _postprocess.postprocess_cuda(conv_out, self.conv.bias)
