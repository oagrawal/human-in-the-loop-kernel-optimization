import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>

torch::Tensor postprocess(torch::Tensor input);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_min(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fminf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}

// The input is stored as [N, H, W, C] in channels-last memory format.
// Each warp reduces the channels for one pixel.
__global__ void min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int pixels,
    int channels
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Eight warps process eight pixels each per block.
    for (int i = 0; i < 8; ++i) {
        const int pixel = blockIdx.x * 64 + warp * 8 + i;
        if (pixel < pixels) {
            float value = CUDART_INF_F;
            for (int c = lane; c < channels; c += 32) {
                value = fminf(value, input[static_cast<int64_t>(pixel) * channels + c]);
            }

            value = warp_min(value);
            if (lane == 0) {
                const float first_tanh = tanhf(value);
                output[pixel] = tanhf(first_tanh);
            }
        }
    }
}

torch::Tensor postprocess(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must be 4D");

    const int n = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int h = static_cast<int>(input.size(2));
    const int w = static_cast<int>(input.size(3));
    const int pixels = n * h * w;

    auto output = torch::empty({n, 1, h, w}, input.options());
    constexpr int threads = 256;
    constexpr int pixels_per_block = 64;
    const int blocks = (pixels + pixels_per_block - 1) / pixels_per_block;

    min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        pixels,
        channels
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_ext = load_inline(
    name="modelnew_tf32_channels_last_epilogue",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["postprocess"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = self.conv(x).contiguous(memory_format=torch.channels_last)
        return _ext.postprocess(y)
