import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>

__global__ void bias_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    long long total_groups,
    int groups_per_batch,
    int spatial)
{
    const long long group =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= total_groups) {
        return;
    }

    const int batch_idx = static_cast<int>(group / groups_per_batch);
    const int pixel_idx = static_cast<int>(group % groups_per_batch) * 4;
    const int valid = min(4, spatial - pixel_idx);
    const long long out_base = static_cast<long long>(batch_idx) * spatial + pixel_idx;

    // A float4 load is aligned when each channel plane has a multiple-of-four
    // spatial size and this group contains four valid pixels.
    if ((spatial & 3) == 0 && valid == 4) {
        float4 mins = make_float4(FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX);

        for (int c = 0; c < channels; ++c) {
            const long long offset =
                (static_cast<long long>(batch_idx) * channels + c) * spatial
                + pixel_idx;
            const float4 values =
                *reinterpret_cast<const float4*>(conv + offset);
            const float b = bias[c];

            mins.x = fminf(mins.x, values.x + b);
            mins.y = fminf(mins.y, values.y + b);
            mins.z = fminf(mins.z, values.z + b);
            mins.w = fminf(mins.w, values.w + b);
        }

        float4 result;
        result.x = tanhf(tanhf(mins.x));
        result.y = tanhf(tanhf(mins.y));
        result.z = tanhf(tanhf(mins.z));
        result.w = tanhf(tanhf(mins.w));
        *reinterpret_cast<float4*>(out + out_base) = result;
    } else {
        // Scalar handling also covers spatial sizes whose channel planes are
        // not float4-aligned, as well as an incomplete final group.
        float m0 = FLT_MAX;
        float m1 = FLT_MAX;
        float m2 = FLT_MAX;
        float m3 = FLT_MAX;

        for (int c = 0; c < channels; ++c) {
            const long long channel_base =
                (static_cast<long long>(batch_idx) * channels + c) * spatial;
            const float b = bias[c];

            if (valid > 0) m0 = fminf(m0, conv[channel_base + pixel_idx] + b);
            if (valid > 1) m1 = fminf(m1, conv[channel_base + pixel_idx + 1] + b);
            if (valid > 2) m2 = fminf(m2, conv[channel_base + pixel_idx + 2] + b);
            if (valid > 3) m3 = fminf(m3, conv[channel_base + pixel_idx + 3] + b);
        }

        if (valid > 0) out[out_base]     = tanhf(tanhf(m0));
        if (valid > 1) out[out_base + 1] = tanhf(tanhf(m1));
        if (valid > 2) out[out_base + 2] = tanhf(tanhf(m2));
        if (valid > 3) out[out_base + 3] = tanhf(tanhf(m3));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    const int groups_per_batch = (spatial + 3) / 4;
    const long long total_groups =
        static_cast<long long>(batch) * groups_per_batch;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_groups + threads - 1) / threads);
    bias_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        total_groups,
        groups_per_batch,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_vectorized_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
