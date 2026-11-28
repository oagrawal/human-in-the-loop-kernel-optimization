import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_post_ops_cpp = r"""
torch::Tensor reduce_tanh_cuda(torch::Tensor x, torch::Tensor bias);
"""

_post_ops_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void reduce_tanh_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int channels) {
    constexpr int warps_per_block = 8;
    constexpr int positions_per_warp = 8;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    // Each warp reduces channels for one spatial position at a time.
    #pragma unroll
    for (int iteration = 0; iteration < positions_per_warp; ++iteration) {
        const int64_t idx =
            static_cast<int64_t>(blockIdx.x) *
                (warps_per_block * positions_per_warp) +
            warp + static_cast<int64_t>(iteration) * warps_per_block;

        float minimum = __int_as_float(0x7f800000);
        int has_nan = 0;

        if (idx < total) {
            for (int c = lane; c < channels; c += 32) {
                const float value = x[idx * channels + c] + bias[c];
                if (isnan(value)) {
                    has_nan = 1;
                } else {
                    minimum = fminf(minimum, value);
                }
            }
        }

        constexpr unsigned mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1) {
            minimum = fminf(minimum, __shfl_down_sync(mask, minimum, offset));
            has_nan |= __shfl_down_sync(mask, has_nan, offset);
        }

        if (lane == 0 && idx < total) {
            const float value = has_nan ? nanf("") : minimum;
            out[idx] = tanhf(tanhf(value));
        }
    }
}

torch::Tensor reduce_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.dim() == 4, "input must be a 4D tensor");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "input must be channels-last contiguous");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1), "bias size must match channels");
    TORCH_CHECK(bias.device() == x.device(), "bias and input must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t total = n * h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    constexpr int positions_per_block = 8 * 8;
    const int blocks = static_cast<int>(
        (total + positions_per_block - 1) / positions_per_block);

    reduce_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels);

    return out;
}
"""

_post_ops = load_inline(
    name="channels_last_fused_channel_min_bias_two_tanh",
    cpp_sources=_post_ops_cpp,
    cuda_sources=_post_ops_cuda,
    functions=["reduce_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        with torch.no_grad():
            self.conv.weight.data = self.conv.weight.data.contiguous(
                memory_format=torch.channels_last
            )

    def forward(self, x):
        conv = self.conv
        x = x.contiguous(memory_format=torch.channels_last)

        y = F.conv2d(
            x,
            conv.weight,
            bias=None,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
        )
        y = y.contiguous(memory_format=torch.channels_last)
        return _post_ops.reduce_tanh_cuda(y, conv.bias)
