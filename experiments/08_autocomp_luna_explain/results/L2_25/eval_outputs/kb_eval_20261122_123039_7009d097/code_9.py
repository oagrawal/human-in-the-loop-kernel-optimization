import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

torch::Tensor fused_conv_reduce(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    return fused_conv_reduce_cuda(
        input, weight, bias,
        stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w, groups);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_reduce_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int Cin, int Hin, int Win,
    int Cout, int Kh, int Kw,
    int Hout, int Wout,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups,
    int64_t total_pixels) {

    const int64_t pixel_idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel_idx >= total_pixels) {
        return;
    }

    const int64_t spatial_out = static_cast<int64_t>(Hout) * Wout;
    const int n = static_cast<int>(pixel_idx / spatial_out);
    const int out_pixel = static_cast<int>(pixel_idx - n * spatial_out);
    const int oh = out_pixel / Wout;
    const int ow = out_pixel - oh * Wout;

    const int channels_per_group = Cin / groups;
    const int outputs_per_group = Cout / groups;
    const int64_t input_batch_base =
        static_cast<int64_t>(n) * Cin * Hin * Win;

    float minimum = 0.0f;
    bool first_output_channel = true;

    for (int group = 0; group < groups; ++group) {
        const int input_channel_base = group * channels_per_group;

        for (int ocg = 0; ocg < outputs_per_group; ++ocg) {
            const int oc = group * outputs_per_group + ocg;
            float sum = 0.0f;

            for (int icg = 0; icg < channels_per_group; ++icg) {
                const int ic = input_channel_base + icg;

                for (int kh = 0; kh < Kh; ++kh) {
                    const int ih = oh * stride_h - pad_h + kh * dilation_h;
                    if (ih < 0 || ih >= Hin) {
                        continue;
                    }

                    for (int kw = 0; kw < Kw; ++kw) {
                        const int iw = ow * stride_w - pad_w + kw * dilation_w;
                        if (iw < 0 || iw >= Win) {
                            continue;
                        }

                        const int64_t input_offset =
                            input_batch_base +
                            (static_cast<int64_t>(ic) * Hin + ih) * Win + iw;
                        const int64_t weight_offset =
                            ((static_cast<int64_t>(oc) * channels_per_group + icg)
                                * Kh + kh) * Kw + kw;

                        sum = fmaf(input[input_offset], weight[weight_offset], sum);
                    }
                }
            }

            const float value = sum + bias[oc];
            if (first_output_channel || isnan(value) || value < minimum) {
                minimum = value;
                first_output_channel = false;
            }
        }
    }

    output[pixel_idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "input, weight, and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "input, weight, and bias must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "input, weight, and bias must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1D bias");

    const int N = static_cast<int>(input.size(0));
    const int Cin = static_cast<int>(input.size(1));
    const int Hin = static_cast<int>(input.size(2));
    const int Win = static_cast<int>(input.size(3));
    const int Cout = static_cast<int>(weight.size(0));
    const int Kh = static_cast<int>(weight.size(2));
    const int Kw = static_cast<int>(weight.size(3));

    TORCH_CHECK(groups > 0 && Cin % groups == 0 && Cout % groups == 0,
                "groups must divide input and output channels");
    TORCH_CHECK(weight.size(1) == Cin / groups && bias.numel() == Cout,
                "weight or bias shape is inconsistent with input and groups");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    const int Hout = static_cast<int>(
        (Hin + 2 * pad_h - dilation_h * (Kh - 1) - 1) / stride_h + 1);
    const int Wout = static_cast<int>(
        (Win + 2 * pad_w - dilation_w * (Kw - 1) - 1) / stride_w + 1);
    TORCH_CHECK(Hout > 0 && Wout > 0, "convolution output dimensions must be positive");

    auto output = torch::empty({N, 1, Hout, Wout}, input.options());
    const int64_t total_pixels = static_cast<int64_t>(N) * Hout * Wout;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_pixels + threads - 1) / threads);

    fused_conv_reduce_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, Cin, Hin, Win, Cout, Kh, Kw, Hout, Wout,
        static_cast<int>(stride_h), static_cast<int>(stride_w),
        static_cast<int>(pad_h), static_cast<int>(pad_w),
        static_cast<int>(dilation_h), static_cast<int>(dilation_w),
        static_cast<int>(groups),
        total_pixels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_conv_reduce_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_reduce"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _EXT.fused_conv_reduce(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
