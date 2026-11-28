import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_post_nchw(torch::Tensor x, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_post_nchw_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t channels,
    int64_t spatial) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t batch = blockIdx.y;
    const int64_t pos = static_cast<int64_t>(blockIdx.x) * 32 + lane;
    const bool valid = pos < spatial;

    float local_min = INFINITY;
    int local_nan = 0;

    // Each warp processes a channel partition. Lanes access adjacent
    // spatial positions, giving coalesced loads from each channel plane.
    for (int64_t c = warp; c < channels; c += 4) {
        if (valid) {
            const int64_t offset = (batch * channels + c) * spatial + pos;
            const float value = x[offset] + bias[c];
            if (isnan(value)) {
                local_nan = 1;
            } else if (value < local_min) {
                local_min = value;
            }
        }
    }

    __shared__ float partial_min[4][32];
    __shared__ int partial_nan[4][32];
    partial_min[warp][lane] = local_min;
    partial_nan[warp][lane] = local_nan;
    __syncthreads();

    if (warp == 0 && valid) {
        float min_value = INFINITY;
        int has_nan = 0;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float v = partial_min[p][lane];
            if (v < min_value) {
                min_value = v;
            }
            has_nan |= partial_nan[p][lane];
        }

        const float reduced = has_nan ? nanf("") : min_value;
        out[batch * spatial + pos] = tanhf(tanhf(reduced));
    }
}

torch::Tensor fused_post_nchw(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4 && bias.dim() == 1, "invalid input dimensions");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous in NCHW format");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    TORCH_CHECK(bias.size(0) == channels, "bias size must match channels");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty({n, 1, h, w}, x.options());

    const int64_t spatial = h * w;
    if (n == 0 || spatial == 0) {
        return out;
    }

    const dim3 blocks(
        static_cast<unsigned int>((spatial + 31) / 32),
        static_cast<unsigned int>(n));

    fused_post_nchw_kernel<<<
        blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_bias_min_tanh_nchw_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_post_nchw"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        x = x.contiguous()

        y = F.conv2d(
            x,
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        y = y.contiguous()

        return _get_fused_extension().fused_post_nchw(y, conv.bias)
