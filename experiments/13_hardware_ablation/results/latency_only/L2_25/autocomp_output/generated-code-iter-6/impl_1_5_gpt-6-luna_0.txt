import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/ops/conv2d.h>
#include <optional>
#include <vector>

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input);

torch::Tensor conv_and_postprocess(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};

    auto conv_output = at::conv2d(
        input,
        weight,
        std::optional<torch::Tensor>(bias),
        stride,
        padding,
        dilation,
        1);

    return channel_min_and_tanh_cuda(conv_output);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void channel_min_and_tanh_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t spatial_size,
    int64_t total_positions) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base =
        batch_idx * channels * spatial_size + spatial_idx;

    float minimum = input[base];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value =
            input[base + static_cast<int64_t>(c) * spatial_size];
        if (isnan(value)) {
            minimum = value;
        } else if (!isnan(minimum) && value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    channel_min_and_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_extension = load_inline(
    name="conv_and_channel_min_tanh_cuda_graph",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_and_postprocess"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        self._graph = None
        self._static_input = None
        self._static_output = None
        self._graph_key = None

    def _make_graph(self, x):
        static_input = torch.empty(
            x.shape, dtype=x.dtype, device=x.device
        )

        with torch.no_grad():
            static_input.copy_(x)

        current_stream = torch.cuda.current_stream(x.device)
        warmup_stream = torch.cuda.Stream(device=x.device)
        warmup_stream.wait_stream(current_stream)

        with torch.cuda.stream(warmup_stream), torch.no_grad():
            for _ in range(3):
                _extension.conv_and_postprocess(
                    static_input, self.conv.weight, self.conv.bias
                )

        current_stream.wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(graph, stream=current_stream):
                static_output = _extension.conv_and_postprocess(
                    static_input, self.conv.weight, self.conv.bias
                )

        self._static_input = static_input
        self._static_output = static_output
        self._graph = graph
        self._graph_key = self._make_graph_key(x)

    def _make_graph_key(self, x):
        return (
            tuple(x.shape),
            x.dtype,
            x.device,
            self.conv.weight.data_ptr(),
            tuple(self.conv.weight.shape),
            tuple(self.conv.weight.stride()),
            self.conv.bias.data_ptr(),
            tuple(self.conv.bias.shape),
        )

    def forward(self, x):
        key = self._make_graph_key(x)
        if self._graph is None or key != self._graph_key:
            self._make_graph(x)

        with torch.no_grad():
            self._static_input.copy_(x)
            self._graph.replay()

        return self._static_output
