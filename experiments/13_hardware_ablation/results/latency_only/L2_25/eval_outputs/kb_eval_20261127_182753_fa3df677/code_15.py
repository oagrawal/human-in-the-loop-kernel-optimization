import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_graph",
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
    int64_t total,
    int64_t channels,
    int64_t plane_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t batch = idx / plane_size;
    const int64_t pixel = idx - batch * plane_size;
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

    output[idx] = tanhf(tanhf(minimum));
}

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t plane_size = input.size(2) * input.size(3);
    const int64_t total = n * plane_size;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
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
        self._graph_key = None

    def _run(self, x):
        return _fused_post.fused_post(self.conv(x))

    def _make_graph_key(self, x):
        parameter_ptrs = tuple(p.data_ptr() for p in self.conv.parameters())
        return (
            tuple(x.shape),
            tuple(x.stride()),
            x.device,
            x.dtype,
            parameter_ptrs,
        )

    def _capture(self, x, key):
        self._static_input = torch.empty_like(
            x, memory_format=torch.preserve_format
        )
        self._static_input.copy_(x)

        # Warm up cuDNN and the custom kernel before capturing.
        warmup_stream = torch.cuda.Stream(device=x.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(warmup_stream), torch.no_grad():
            for _ in range(3):
                tmp = self._run(self._static_input)

        torch.cuda.current_stream(x.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(x.device)

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(graph):
                self._static_output = self._run(self._static_input)

        self._graph = graph
        self._graph_key = key

    def forward(self, x):
        key = self._make_graph_key(x)
        if self._graph is None or key != self._graph_key:
            self._capture(x, key)

        # The captured graph uses fixed addresses; stage new input before replay.
        self._static_input.copy_(x)
        self._graph.replay()
        return self._static_output
