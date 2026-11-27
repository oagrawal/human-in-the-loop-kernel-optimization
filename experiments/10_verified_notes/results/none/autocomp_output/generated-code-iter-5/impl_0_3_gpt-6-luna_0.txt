import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor input, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_post_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t spatial,
    int64_t groups_per_batch,
    int64_t total_groups)
{
    const int64_t group =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= total_groups) {
        return;
    }

    const int64_t n = group / groups_per_batch;
    const int64_t group_in_batch = group - n * groups_per_batch;
    const int64_t pos = group_in_batch * 4;
    const int64_t valid = min(static_cast<int64_t>(4), spatial - pos);

    const int64_t input_base =
        n * static_cast<int64_t>(channels) * spatial + pos;
    const int64_t output_base = n * spatial + pos;

    // Every channel plane must be aligned for vector loads. The output
    // address must also be aligned for the float4 store.
    const bool aligned =
        valid == 4 &&
        ((input_base & 3LL) == 0) &&
        ((output_base & 3LL) == 0) &&
        (channels == 1 || (spatial & 3LL) == 0);

    if (aligned) {
        float4 first = *reinterpret_cast<const float4*>(input + input_base);
        const float b0 = bias[0];
        float4 minimum = make_float4(
            first.x + b0, first.y + b0, first.z + b0, first.w + b0);

        for (int c = 1; c < channels; ++c) {
            const int64_t offset =
                input_base + static_cast<int64_t>(c) * spatial;
            const float4 values =
                *reinterpret_cast<const float4*>(input + offset);
            const float b = bias[c];
            minimum.x = fminf(minimum.x, values.x + b);
            minimum.y = fminf(minimum.y, values.y + b);
            minimum.z = fminf(minimum.z, values.z + b);
            minimum.w = fminf(minimum.w, values.w + b);
        }

        minimum.x = tanhf(tanhf(minimum.x));
        minimum.y = tanhf(tanhf(minimum.y));
        minimum.z = tanhf(tanhf(minimum.z));
        minimum.w = tanhf(tanhf(minimum.w));

        *reinterpret_cast<float4*>(output + output_base) = minimum;
    } else {
        // Scalar path also handles incomplete groups and unaligned addresses.
        for (int lane = 0; lane < valid; ++lane) {
            const int64_t pos_in_batch = pos + lane;
            const int64_t out_idx = n * spatial + pos_in_batch;
            const int64_t in_idx =
                n * static_cast<int64_t>(channels) * spatial + pos_in_batch;

            float minimum = input[in_idx] + bias[0];
            for (int c = 1; c < channels; ++c) {
                const float value =
                    input[in_idx + static_cast<int64_t>(c) * spatial] + bias[c];
                minimum = fminf(minimum, value);
            }
            output[out_idx] = tanhf(tanhf(minimum));
        }
    }
}

torch::Tensor fused_post_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && bias.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && bias.dim() == 1,
                "expected a 4D input and 1D bias");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    TORCH_CHECK(bias.size(0) == channels, "bias size must match channels");

    const int64_t spatial = static_cast<int64_t>(height) * width;
    const int64_t groups_per_batch = (spatial + 3) / 4;
    const int64_t total_groups =
        static_cast<int64_t>(batch) * groups_per_batch;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    if (total_groups > 0) {
        constexpr int threads = 256;
        const int blocks =
            static_cast<int>((total_groups + threads - 1) / threads);

        fused_post_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial,
            groups_per_batch,
            total_groups);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_fused_post_ext = load_inline(
    name="fused_min_double_tanh_vectorized_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_post_cuda"],
    extra_cflags=["-O3"],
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
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_post_ext.fused_post_cuda(y, self.conv.bias)
