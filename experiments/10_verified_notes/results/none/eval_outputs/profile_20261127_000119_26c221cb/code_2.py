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
    const int64_t pos = (group % groups_per_batch) * 4;
    const int64_t batch_base = n * static_cast<int64_t>(channels) * spatial;

    // When spatial is divisible by four, every channel plane and every
    // four-element position group is aligned for float4 accesses.
    if ((spatial & 3) == 0 && pos + 3 < spatial) {
        const int64_t first = batch_base + pos;
        const float4* first_ptr =
            reinterpret_cast<const float4*>(input + first);
        float4 minimum = *first_ptr;
        minimum.x += bias[0];
        minimum.y += bias[0];
        minimum.z += bias[0];
        minimum.w += bias[0];

        for (int c = 1; c < channels; ++c) {
            const int64_t offset =
                batch_base + static_cast<int64_t>(c) * spatial + pos;
            const float4 value =
                *reinterpret_cast<const float4*>(input + offset);
            const float bc = bias[c];
            minimum.x = fminf(minimum.x, value.x + bc);
            minimum.y = fminf(minimum.y, value.y + bc);
            minimum.z = fminf(minimum.z, value.z + bc);
            minimum.w = fminf(minimum.w, value.w + bc);
        }

        float4 result;
        result.x = tanhf(tanhf(minimum.x));
        result.y = tanhf(tanhf(minimum.y));
        result.z = tanhf(tanhf(minimum.z));
        result.w = tanhf(tanhf(minimum.w));

        const int64_t out_offset = n * spatial + pos;
        *reinterpret_cast<float4*>(output + out_offset) = result;
    } else {
        // Scalar handling also covers partial per-batch tails and spatial
        // sizes for which channel planes are not float4-aligned.
        for (int lane = 0; lane < 4; ++lane) {
            const int64_t p = pos + lane;
            if (p >= spatial) {
                break;
            }

            const int64_t base = batch_base + p;
            float minimum = input[base] + bias[0];
            for (int c = 1; c < channels; ++c) {
                const float value =
                    input[base + static_cast<int64_t>(c) * spatial] + bias[c];
                minimum = fminf(minimum, value);
            }
            output[n * spatial + p] = tanhf(tanhf(minimum));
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

    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_groups + threads - 1) / threads);
    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial,
        groups_per_batch,
        total_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_post_ext = load_inline(
    name="fused_min_double_tanh_cuda",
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
