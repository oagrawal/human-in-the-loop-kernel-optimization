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
#include <stdint.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_vectors,
    int64_t vectors_per_batch,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vectors) {
        return;
    }

    const int64_t batch = idx / vectors_per_batch;
    const int64_t pos_vec = idx - batch * vectors_per_batch;
    const int64_t base_vec =
        batch * static_cast<int64_t>(channels) * vectors_per_batch + pos_vec;

    const float4* __restrict__ raw4 =
        reinterpret_cast<const float4*>(raw);
    float4* __restrict__ out4 =
        reinterpret_cast<float4*>(out);

    float4 minimum = raw4[base_vec];
    const float b0 = bias[0];
    minimum.x += b0;
    minimum.y += b0;
    minimum.z += b0;
    minimum.w += b0;

    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        float4 value = raw4[base_vec + static_cast<int64_t>(c) * vectors_per_batch];
        const float bc = bias[c];
        value.x += bc;
        value.y += bc;
        value.z += bc;
        value.w += bc;

        minimum.x = fminf(minimum.x, value.x);
        minimum.y = fminf(minimum.y, value.y);
        minimum.z = fminf(minimum.z, value.z);
        minimum.w = fminf(minimum.w, value.w);
    }

    minimum.x = tanhf(tanhf(minimum.x));
    minimum.y = tanhf(tanhf(minimum.y));
    minimum.z = tanhf(tanhf(minimum.z));
    minimum.w = tanhf(tanhf(minimum.w));
    out4[idx] = minimum;
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t vectors_per_batch = spatial / 4;
    const int64_t total_vectors = batch * vectors_per_batch;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_vectors + threads - 1) / threads);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total_vectors,
            vectors_per_batch,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_min_tanh_vectorized",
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
