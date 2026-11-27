import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_ops = None


def _get_fused_ops():
    global _fused_ops
    if _fused_ops is None:
        cpp_sources = r"""
        torch::Tensor min_tanh_channels_last(torch::Tensor x, torch::Tensor bias);
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <cmath>

        __device__ __forceinline__ float nan_propagating_min(float a, float b) {
            if (isnan(b)) {
                return b;
            }
            if (!isnan(a) && b < a) {
                return b;
            }
            return a;
        }

        // Each warp reduces the channels of one spatial pixel.
        __global__ void min_tanh_channels_last_kernel(
            const float* __restrict__ input,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int channels,
            int64_t total_pixels)
        {
            const int lane = threadIdx.x & 31;
            const int warp_in_block = threadIdx.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * 8 + warp_in_block;

            if (pixel >= total_pixels) {
                return;
            }

            float m = CUDART_INF_F;
            const int64_t pixel_base = pixel * channels;

            for (int c = lane; c < channels; c += 32) {
                const float v = input[pixel_base + c] + bias[c];
                m = nan_propagating_min(m, v);
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, m, offset);
                m = nan_propagating_min(m, other);
            }

            if (lane == 0) {
                output[pixel] = tanhf(tanhf(m));
            }
        }

        torch::Tensor min_tanh_channels_last(
            torch::Tensor x,
            torch::Tensor bias)
        {
            TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
            TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
            TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
            TORCH_CHECK(
                x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "x must be channels-last contiguous");

            TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
            TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
            TORCH_CHECK(bias.dim() == 1, "bias must be one-dimensional");
            TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
            TORCH_CHECK(
                bias.size(0) == x.size(1),
                "bias size must match channels");
            TORCH_CHECK(
                bias.device() == x.device(),
                "bias and x must share a device");

            const int n = static_cast<int>(x.size(0));
            const int c = static_cast<int>(x.size(1));
            const int h = static_cast<int>(x.size(2));
            const int w = static_cast<int>(x.size(3));
            const int64_t total_pixels =
                static_cast<int64_t>(n) * h * w;

            auto output = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;  // 8 warps, one pixel per warp
            const int blocks = static_cast<int>((total_pixels + 7) / 8);
            min_tanh_channels_last_kernel<<<
                blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<float>(),
                    bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    c,
                    total_pixels);

            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        """

        _fused_ops = load_inline(
            name="conv_min_double_tanh_channels_last",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_tanh_channels_last"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _fused_ops


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        self._fused_ops = _get_fused_ops()

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return self._fused_ops.min_tanh_channels_last(y, self.conv.bias)
