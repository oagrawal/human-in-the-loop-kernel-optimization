import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor postprocess(torch::Tensor input);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_tanh_twice_nhwc_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t pixels,
    int channels)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * 4 + warp;

    if (pixel >= pixels) {
        return;
    }

    float local_min = CUDART_INF_F;
    for (int c = lane; c < channels; c += 32) {
        local_min = fminf(local_min, input[pixel * channels + c]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_min = fminf(
            local_min,
            __shfl_down_sync(0xffffffff, local_min, offset));
    }

    if (lane == 0) {
        output[pixel] = tanhf(tanhf(local_min));
    }
}

torch::Tensor postprocess(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last contiguous");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t n = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int64_t pixels = n * h * w;

    auto output = torch::empty(
        {n, 1, h, w},
        input.options().memory_format(at::MemoryFormat::Contiguous));

    constexpr int threads = 128;
    const int blocks = static_cast<int>((pixels + 3) / 4);

    min_tanh_twice_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            pixels,
            channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_POSTPROCESS = load_inline(
    name="channels_last_min_tanh_twice",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["postprocess"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        x = x.contiguous(memory_format=torch.channels_last)
        return _POSTPROCESS.postprocess(x)
