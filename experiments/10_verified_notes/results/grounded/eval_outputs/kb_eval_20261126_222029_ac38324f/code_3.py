import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postprocess_cpp = r"""
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t vectors_per_batch,
    int64_t spatial,
    int channels) {
    const int64_t vector_idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_vectors = vectors_per_batch * gridDim.y;
    if (vector_idx >= total_vectors) {
        return;
    }

    const int64_t batch = vector_idx / vectors_per_batch;
    const int64_t pos = (vector_idx - batch * vectors_per_batch) * 4;
    const int64_t base = batch * channels * spatial + pos;

    const float4 first =
        *reinterpret_cast<const float4*>(raw + base);
    float4 minimum = make_float4(
        first.x + bias[0], first.y + bias[0],
        first.z + bias[0], first.w + bias[0]);

    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float4 values =
            *reinterpret_cast<const float4*>(
                raw + base + static_cast<int64_t>(c) * spatial);
        const float channel_bias = bias[c];
        minimum.x = fminf(minimum.x, values.x + channel_bias);
        minimum.y = fminf(minimum.y, values.y + channel_bias);
        minimum.z = fminf(minimum.z, values.z + channel_bias);
        minimum.w = fminf(minimum.w, values.w + channel_bias);
    }

    const float4 result = make_float4(
        tanhf(tanhf(minimum.x)),
        tanhf(tanhf(minimum.y)),
        tanhf(tanhf(minimum.z)),
        tanhf(tanhf(minimum.w)));

    *reinterpret_cast<float4*>(out + batch * spatial + pos) = result;
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t vectors_per_batch = spatial / 4;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int64_t total_vectors = batch * vectors_per_batch;
    const int blocks = static_cast<int>((total_vectors + threads - 1) / threads);

    // Encode the batch count in grid.y so each thread can map its vector index
    // to a batch and an aligned four-element spatial position.
    dim3 grid(blocks, 1);
    fused_postprocess_kernel<<<
        grid, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            vectors_per_batch,
            spatial,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_min_tanh_vector4",
    cpp_sources=_fused_postprocess_cpp,
    cuda_sources=_fused_postprocess_cuda,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_postprocess.fused_postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
