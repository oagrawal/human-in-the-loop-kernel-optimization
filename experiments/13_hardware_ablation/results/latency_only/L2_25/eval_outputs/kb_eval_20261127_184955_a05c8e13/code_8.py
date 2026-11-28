import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_2d_grid",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output);

torch::Tensor fused_post(torch::Tensor input) {
    const auto n = input.size(0);
    const auto h = input.size(2);
    const auto w = input.size(3);

    auto output = torch::empty({n, 1, h, w}, input.options());
    launch_fused_min_tanh(input, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t channels,
    int64_t plane_size) {
    const int64_t batch = static_cast<int64_t>(blockIdx.y);
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (pixel >= plane_size) {
        return;
    }

    const int64_t base = batch * channels * plane_size + pixel;

    float minimum = input[base];
    bool nan_seen = isnan(minimum);

    for (int64_t c = 1; c < channels; ++c) {
        const float value = input[base + c * plane_size];
        if (isnan(value)) {
            minimum = value;
            nan_seen = true;
        } else if (!nan_seen && value < minimum) {
            minimum = value;
        }
    }

    const int64_t output_idx = batch * plane_size + pixel;
    output[output_idx] = tanhf(tanhf(minimum));
}

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t plane_size = input.size(2) * input.size(3);

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((plane_size + threads - 1) / threads),
        static_cast<unsigned int>(n));

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        plane_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_post"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        self._graph = None
        self._static_input = None
        self._static_output = None
        self._graph_signature = None

    def _run(self, x):
        return _fused_post.fused_post(self.conv(x))

    def _capture(self, x):
        self._graph_signature = (tuple(x.shape), x.dtype, x.device)
        self._static_input = torch.empty_like(x)
        self._static_input.copy_(x)

        current_stream = torch.cuda.current_stream(x.device)
        warmup_stream = torch.cuda.Stream(device=x.device)
        warmup_stream.wait_stream(current_stream)

        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(3):
                self._run(self._static_input)

        current_stream.wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(graph):
                static_output = self._run(self._static_input)

        self._graph = graph
        self._static_output = static_output

    def forward(self, x):
        signature = (tuple(x.shape), x.dtype, x.device)
        if self._graph is None:
            self._capture(x)
        elif signature != self._graph_signature:
            raise ValueError(
                "CUDA Graph replay requires a fixed input shape, dtype, and device"
            )

        self._static_input.copy_(x)
        self._graph.replay()

        # Return independent storage for each invocation.
        return self._static_output.clone()
