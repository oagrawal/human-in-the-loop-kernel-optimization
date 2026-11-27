import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = None


def _get_extension():
    global _ext
    if _ext is None:
        cpp_source = r"""
        #include <torch/extension.h>

        torch::Tensor fused_min_tanh(torch::Tensor x);
        """

        cuda_source = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda_runtime.h>
        #include <cmath>

        __global__ void min_tanh_kernel(
            const float* __restrict__ input,
            float* __restrict__ output,
            long long total,
            int channels,
            int height,
            int width
        ) {
            const long long idx =
                static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) {
                return;
            }

            const int spatial = height * width;
            const int pixel = static_cast<int>(idx % spatial);
            const int batch = static_cast<int>(idx / spatial);

            float minimum = CUDART_INF_F;
            for (int c = 0; c < channels; ++c) {
                const long long offset =
                    (static_cast<long long>(batch) * channels + c) * spatial + pixel;
                const float value = input[offset];

                // torch.min propagates NaNs.
                if (isnan(value)) {
                    minimum = value;
                    break;
                }
                minimum = fminf(minimum, value);
            }

            output[idx] = tanhf(tanhf(minimum));
        }

        torch::Tensor fused_min_tanh(torch::Tensor x) {
            TORCH_CHECK(x.is_cuda(), "input must be CUDA");
            TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
            TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
            TORCH_CHECK(x.dim() == 4, "input must be 4D");

            const int64_t n = x.size(0);
            const int channels = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));

            auto output = at::empty({n, 1, height, width}, x.options());
            const long long total =
                static_cast<long long>(n) * height * width;

            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + threads - 1) / threads);

            min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                x.data_ptr<float>(),
                output.data_ptr<float>(),
                total,
                channels,
                height,
                width
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        """

        _ext = load_inline(
            name="fused_min_tanh_extension",
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            functions=["fused_min_tanh"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    """Convolution followed by a fused channelwise minimum and two tanh operations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return _get_extension().fused_min_tanh(x)
