import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post(
    torch::Tensor conv_out,
    torch::Tensor bias);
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

__device__ __forceinline__ int64_t pixel_base(
    int64_t pixel,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_h,
    int64_t stride_w)
{
    const int64_t spatial = height * width;
    const int64_t n = pixel / spatial;
    const int64_t hw = pixel - n * spatial;
    const int64_t h = hw / width;
    const int64_t w = hw - h * width;
    return n * stride_n + h * stride_h + w * stride_w;
}

// For channel-first output, adjacent threads process adjacent pixels so
// accesses across threads are coalesced for each channel.
__global__ void fused_post_channel_first_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int channels,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w)
{
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= total_pixels) {
        return;
    }

    const int64_t base = pixel_base(
        pixel, height, width, stride_n, stride_h, stride_w);

    float min_val = INFINITY;
    bool has_nan = false;

    for (int c = 0; c < channels; ++c) {
        const float v =
            conv_out[base + static_cast<int64_t>(c) * stride_c] + bias[c];
        if (isnan(v)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, v);
        }
    }

    const float reduced = has_nan ? NAN : min_val;
    output[pixel] = tanhf(tanhf(reduced));
}

// For channel-last output, one warp processes one pixel and reads channels
// coalesced across the warp.
__global__ void fused_post_channel_last_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int channels,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w)
{
    constexpr unsigned int mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    float local_min = INFINITY;
    bool local_nan = false;

    if (pixel < total_pixels) {
        const int64_t base = pixel_base(
            pixel, height, width, stride_n, stride_h, stride_w);
        for (int c = lane; c < channels; c += 32) {
            const float v =
                conv_out[base + static_cast<int64_t>(c) * stride_c] + bias[c];
            if (isnan(v)) {
                local_nan = true;
            } else {
                local_min = fminf(local_min, v);
            }
        }
    }

    const unsigned int nan_votes = __ballot_sync(mask, local_nan);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        local_min = fminf(local_min, other);
    }

    if (lane == 0 && pixel < total_pixels) {
        const float reduced = nan_votes ? NAN : local_min;
        output[pixel] = tanhf(tanhf(reduced));
    }
}

torch::Tensor fused_post(
    torch::Tensor conv_out,
    torch::Tensor bias)
{
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.device() == bias.device(),
                "inputs must be on the same CUDA device");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat,
                "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int64_t n = conv_out.size(0);
    const int channels = static_cast<int>(conv_out.size(1));
    const int64_t height = conv_out.size(2);
    const int64_t width = conv_out.size(3);
    const int64_t total_pixels = n * height * width;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    if (total_pixels > 0) {
        const int64_t stride_n = conv_out.stride(0);
        const int64_t stride_c = conv_out.stride(1);
        const int64_t stride_h = conv_out.stride(2);
        const int64_t stride_w = conv_out.stride(3);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();

        if (stride_c == 1) {
            constexpr int threads = 128;
            const int blocks = static_cast<int>((total_pixels + 3) / 4);
            fused_post_channel_last_kernel<<<blocks, threads, 0, stream>>>(
                conv_out.data_ptr<float>(),
                bias.data_ptr<float>(),
                output.data_ptr<float>(),
                total_pixels,
                channels,
                height,
                width,
                stride_n,
                stride_c,
                stride_h,
                stride_w);
        } else {
            constexpr int threads = 256;
            const int blocks = static_cast<int>(
                (total_pixels + threads - 1) / threads);
            fused_post_channel_first_kernel<<<blocks, threads, 0, stream>>>(
                conv_out.data_ptr<float>(),
                bias.data_ptr<float>(),
                output.data_ptr<float>(),
                total_pixels,
                channels,
                height,
                width,
                stride_n,
                stride_c,
                stride_h,
                stride_w);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_native_layout_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    with_cuda=True,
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
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_post_module.fused_post(conv_out, self.conv.bias)
