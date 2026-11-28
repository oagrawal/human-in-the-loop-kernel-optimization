import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh", &fused_conv_min_tanh,
          "Fused convolution, channel min, and tanh");
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_pixels,
    int64_t out_spatial,
    int64_t in_h,
    int64_t in_w,
    int64_t out_w,
    int64_t x_stride_n,
    int64_t x_stride_c,
    int64_t x_stride_h,
    int64_t x_stride_w,
    int64_t w_stride_o,
    int64_t w_stride_i,
    int64_t w_stride_h,
    int64_t w_stride_w,
    int channels_out,
    int channels_in_per_group,
    int channels_out_per_group,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w)
{
    const int64_t pixel_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel_index >= total_pixels) {
        return;
    }

    const int64_t n = pixel_index / out_spatial;
    const int64_t p = pixel_index - n * out_spatial;
    const int64_t oh = p / out_w;
    const int64_t ow = p - oh * out_w;

    float min_value = CUDART_INF_F;

    for (int oc = 0; oc < channels_out; ++oc) {
        const int group = oc / channels_out_per_group;
        float acc = 0.0f;

        for (int ic = 0; ic < channels_in_per_group; ++ic) {
            const int input_channel = group * channels_in_per_group + ic;

            for (int ky = 0; ky < kernel_h; ++ky) {
                const int64_t iy =
                    oh * stride_h - pad_h + static_cast<int64_t>(ky) * dilation_h;
                if (iy < 0 || iy >= in_h) {
                    continue;
                }

                for (int kx = 0; kx < kernel_w; ++kx) {
                    const int64_t ix =
                        ow * stride_w - pad_w + static_cast<int64_t>(kx) * dilation_w;
                    if (ix < 0 || ix >= in_w) {
                        continue;
                    }

                    const int64_t x_offset =
                        n * x_stride_n +
                        static_cast<int64_t>(input_channel) * x_stride_c +
                        iy * x_stride_h + ix * x_stride_w;
                    const int64_t w_offset =
                        static_cast<int64_t>(oc) * w_stride_o +
                        static_cast<int64_t>(ic) * w_stride_i +
                        static_cast<int64_t>(ky) * w_stride_h +
                        static_cast<int64_t>(kx) * w_stride_w;

                    acc = fmaf(x[x_offset], weight[w_offset], acc);
                }
            }
        }

        min_value = fminf(min_value, acc + bias[oc]);
    }

    min_value = tanhf(min_value);
    min_value = tanhf(min_value);
    out[pixel_index] = min_value;
}

torch::Tensor fused_conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "Expected float32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "Expected NCHW input, OIHW weights, and 1D bias");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
    TORCH_CHECK(groups > 0, "groups must be positive");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "Stride and dilation must be positive");
    TORCH_CHECK(x.size(1) % groups == 0 && weight.size(0) % groups == 0,
                "Input and output channels must be divisible by groups");
    TORCH_CHECK(weight.size(1) == x.size(1) / groups,
                "Weight input-channel dimension does not match input/groups");
    TORCH_CHECK(bias.size(0) == weight.size(0),
                "Bias size must match output channels");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(),
                "All tensors must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t channels_in = x.size(1);
    const int64_t in_h = x.size(2);
    const int64_t in_w = x.size(3);
    const int64_t channels_out = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    const int64_t out_h =
        (in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "Invalid convolution output size");

    auto out = torch::empty({n, 1, out_h, out_w}, x.options());
    const int64_t out_spatial = out_h * out_w;
    const int64_t total_pixels = n * out_spatial;

    if (total_pixels == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int64_t block_count = (total_pixels + threads - 1) / threads;

    fused_conv_min_tanh_kernel<<<
        static_cast<unsigned int>(block_count),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total_pixels,
            out_spatial,
            in_h,
            in_w,
            out_w,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            weight.stride(0),
            weight.stride(1),
            weight.stride(2),
            weight.stride(3),
            static_cast<int>(channels_out),
            static_cast<int>(channels_in / groups),
            static_cast<int>(channels_out / groups),
            static_cast<int>(kernel_h),
            static_cast<int>(kernel_w),
            static_cast<int>(stride_h),
            static_cast<int>(stride_w),
            static_cast<int>(pad_h),
            static_cast<int>(pad_w),
            static_cast<int>(dilation_h),
            static_cast<int>(dilation_w));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cuda_ops = load_inline(
    name="fused_conv_min_tanh_extension",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return _cuda_ops.fused_conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
