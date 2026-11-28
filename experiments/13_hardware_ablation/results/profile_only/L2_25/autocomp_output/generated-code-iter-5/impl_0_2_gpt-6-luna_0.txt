import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_EXT = None


def _get_extension():
    global _EXT
    if _EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        );
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <float.h>

        __global__ void min_bias_tanh_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t spatial,
            int64_t total
        ) {
            const int lane = threadIdx.x & 31;
            const int warp_in_block = threadIdx.x >> 5;
            const int warps_per_block = blockDim.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * warps_per_block +
                warp_in_block;

            float v = FLT_MAX;
            if (pixel < total) {
                const int64_t n = pixel / spatial;
                const int64_t p = pixel - n * spatial;
                const int64_t base = n * spatial * channels + p * channels;

                for (int64_t c = lane; c < channels; c += 32) {
                    const float candidate = x[base + c] + bias[c];
                    if (candidate < v) {
                        v = candidate;
                    }
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) {
                    v = other;
                }
            }

            if (lane == 0 && pixel < total) {
                out[pixel] = tanhf(tanhf(v));
            }
        }

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        ) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);
            const int64_t spatial = h * w;
            const int64_t total = n * spatial;

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 128;
            constexpr int warps_per_block = threads / 32;
            const int blocks =
                static_cast<int>((total + warps_per_block - 1) / warps_per_block);

            min_bias_tanh_kernel<<<
                blocks,
                threads,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                spatial,
                total
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_channels_last_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_bias_tanh_cuda"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, bias=False
        ).to(memory_format=torch.channels_last)

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

        self._cuda_graph = None
        self._static_x = None
        self._static_conv = None
        self._static_out = None
        self._graph_signature = None

    def _capture_for(self, x):
        self._static_x = torch.empty_like(
            x, memory_format=torch.channels_last
        )
        self._static_x.copy_(x)

        ext = _get_extension()
        current_stream = torch.cuda.current_stream(device=x.device)
        warmup_stream = torch.cuda.Stream(device=x.device)
        warmup_stream.wait_stream(current_stream)

        # Run cuDNN eagerly before capture so benchmark-based algorithm
        # selection and any one-time initialization happen outside the graph.
        with torch.no_grad(), torch.cuda.stream(warmup_stream):
            for _ in range(3):
                warm_conv = self.conv(self._static_x)
                warm_out = ext.min_bias_tanh_cuda(warm_conv, self.bias)

        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(device=x.device)

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(graph, stream=current_stream):
                self._static_conv = self.conv(self._static_x)
                self._static_out = ext.min_bias_tanh_cuda(
                    self._static_conv, self.bias
                )

        self._cuda_graph = graph
        self._graph_signature = (tuple(x.shape), x.device, x.dtype)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        signature = (tuple(x.shape), x.device, x.dtype)
        if self._cuda_graph is None:
            self._capture_for(x)
        elif signature != self._graph_signature:
            raise RuntimeError(
                "CUDA graph replay requires the same input shape, device, and dtype."
            )

        # The copy stays outside the graph; the graph reuses its static input
        # and output buffers on every replay.
        with torch.no_grad():
            self._static_x.copy_(x)
            self._cuda_graph.replay()

        return self._static_out
