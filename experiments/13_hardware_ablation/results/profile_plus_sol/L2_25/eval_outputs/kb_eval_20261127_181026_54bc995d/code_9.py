import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_ext = None


def _get_extension():
    global _ext
    if _ext is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor postprocess_cuda(torch::Tensor x, torch::Tensor bias);

        torch::Tensor postprocess(torch::Tensor x, torch::Tensor bias) {
            TORCH_CHECK(x.is_cuda() && bias.is_cuda(),
                        "inputs must be CUDA tensors");
            TORCH_CHECK(x.scalar_type() == at::kFloat,
                        "x must be float32");
            TORCH_CHECK(bias.scalar_type() == at::kFloat,
                        "bias must be float32");
            TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                        "x must be channels-last contiguous");
            TORCH_CHECK(bias.is_contiguous(),
                        "bias must be contiguous");
            return postprocess_cuda(x, bias);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <math.h>

        __global__ void reduce_bias_tanh_channels_last_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int channels,
            int64_t spatial)
        {
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int64_t s = static_cast<int64_t>(blockIdx.x) * 8 + warp;
            const int n = blockIdx.y;

            if (s >= spatial) return;

            const int64_t pixel_base =
                (static_cast<int64_t>(n) * spatial + s) * channels;

            float v = CUDART_INF_F;
            for (int c = lane; c < channels; c += 32) {
                const float candidate = x[pixel_base + c] + bias[c];
                if (candidate < v) v = candidate;
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (lane < offset && other < v) v = other;
            }

            if (lane == 0) {
                v = tanhf(v);
                v = tanhf(v);
                out[static_cast<int64_t>(n) * spatial + s] = v;
            }
        }

        torch::Tensor postprocess_cuda(torch::Tensor x, torch::Tensor bias) {
            const int n = static_cast<int>(x.size(0));
            const int channels = static_cast<int>(x.size(1));
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);
            const int64_t spatial = h * w;

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;
            const dim3 blocks(
                static_cast<unsigned int>((spatial + 7) / 8),
                static_cast<unsigned int>(n));

            reduce_bias_tanh_channels_last_kernel<<<
                blocks, threads, 0, at::cuda::getCurrentCUDAStream()
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                spatial);

            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _ext = load_inline(
            name="fused_channel_min_tanh_channels_last_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["postprocess"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        with torch.no_grad():
            self.conv.weight.data = self.conv.weight.data.contiguous(
                memory_format=torch.channels_last
            )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        conv = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _get_extension().postprocess(conv, self.conv.bias)
