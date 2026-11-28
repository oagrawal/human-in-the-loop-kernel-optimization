import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_POSTPROCESS_EXT = None


def _get_postprocess_ext():
    global _POSTPROCESS_EXT
    if _POSTPROCESS_EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_postprocess(torch::Tensor x);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_postprocess", &fused_postprocess);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>

        template <int ITEMS>
        __global__ void min_and_two_tanh_channels_last_kernel(
            const float* __restrict__ input,
            float* __restrict__ output,
            int channels,
            int spatial_size)
        {
            const int p0 = blockIdx.x * blockDim.x * ITEMS + threadIdx.x;
            const int batch = blockIdx.y;

            #pragma unroll
            for (int item = 0; item < ITEMS; ++item) {
                const int p = p0 + item * blockDim.x;
                if (p < spatial_size) {
                    // Channels-last physical layout: [batch, spatial, channel].
                    const int base = (batch * spatial_size + p) * channels;

                    float v = input[base];
                    for (int c = 1; c < channels; ++c) {
                        v = fminf(v, input[base + c]);
                    }

                    output[batch * spatial_size + p] = tanhf(tanhf(v));
                }
            }
        }

        torch::Tensor fused_postprocess(torch::Tensor x) {
            TORCH_CHECK(x.is_cuda(), "input must be CUDA");
            TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
            TORCH_CHECK(x.dim() == 4, "input must be four-dimensional");
            TORCH_CHECK(
                x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last contiguous");

            const int batches = static_cast<int>(x.size(0));
            const int channels = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));
            const int spatial_size = height * width;

            auto output = torch::empty(
                {batches, 1, height, width},
                x.options().memory_format(at::MemoryFormat::ChannelsLast));

            constexpr int THREADS = 256;
            constexpr int ITEMS = 4;
            const dim3 block(THREADS);
            const dim3 grid(
                (spatial_size + THREADS * ITEMS - 1) / (THREADS * ITEMS),
                batches);

            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            min_and_two_tanh_channels_last_kernel<ITEMS><<<grid, block, 0, stream>>>(
                x.data_ptr<float>(),
                output.data_ptr<float>(),
                channels,
                spatial_size);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return output;
        }
        """

        _POSTPROCESS_EXT = load_inline(
            name="fused_min_two_tanh_channels_last_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _POSTPROCESS_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        return _get_postprocess_ext().fused_postprocess(x)
