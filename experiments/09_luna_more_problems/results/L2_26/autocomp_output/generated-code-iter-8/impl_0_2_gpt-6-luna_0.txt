import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_pad_d, int output_pad_h, int output_pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups);

torch::Tensor fused_conv_transpose(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_pad_d, int output_pad_h, int output_pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups) {
    return fused_conv_transpose_cuda(
        input, weight, bias, add,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        output_pad_d, output_pad_h, output_pad_w,
        dilation_d, dilation_h, dilation_w, groups);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float apply_epilogue(
    float conv_value, float bias_value, float add_value) {
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Computes one contiguous NCDHW output element. The input is read in
// channels-last-3d format, matching the layout used by the original forward.
__global__ void fused_transpose_conv_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ add,
    float* __restrict__ output,
    long long total,
    int in_d, int in_h, int in_w, int in_channels,
    int out_d, int out_h, int out_w, int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups,
    int in_channels_per_group,
    int out_channels_per_group) {

    const long long index =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;

    const long long spatial_size = (long long)out_d * out_h * out_w;
    const long long batch = index / ((long long)out_channels * spatial_size);
    const int out_channel =
        (int)((index / spatial_size) % out_channels);
    long long spatial = index % spatial_size;

    const int out_w_pos = (int)(spatial % out_w);
    spatial /= out_w;
    const int out_h_pos = (int)(spatial % out_h);
    const int out_d_pos = (int)(spatial / out_h);

    const int group = out_channel / out_channels_per_group;
    const int local_out_channel = out_channel % out_channels_per_group;
    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        const int d_numerator = out_d_pos + pad_d - kd * dilation_d;
        if (d_numerator < 0 || d_numerator % stride_d != 0) continue;
        const int in_d_pos = d_numerator / stride_d;
        if (in_d_pos >= in_d) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            const int h_numerator = out_h_pos + pad_h - kh * dilation_h;
            if (h_numerator < 0 || h_numerator % stride_h != 0) continue;
            const int in_h_pos = h_numerator / stride_h;
            if (in_h_pos >= in_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                const int w_numerator = out_w_pos + pad_w - kw * dilation_w;
                if (w_numerator < 0 || w_numerator % stride_w != 0) continue;
                const int in_w_pos = w_numerator / stride_w;
                if (in_w_pos >= in_w) continue;

                const long long input_base =
                    (((batch * in_d + in_d_pos) * in_h + in_h_pos) * in_w
                      + in_w_pos) * in_channels + group * in_channels_per_group;
                const long long weight_base =
                    ((long long)group * in_channels_per_group
                     * out_channels_per_group
                     + (long long)local_out_channel) *
                        ((long long)kernel_d * kernel_h * kernel_w)
                    + ((long long)kd * kernel_h + kh) * kernel_w + kw;

                for (int ic = 0; ic < in_channels_per_group; ++ic) {
                    const int input_channel = group * in_channels_per_group + ic;
                    const long long input_offset =
                        input_base + ic;
                    const long long weight_offset =
                        ((long long)input_channel * out_channels_per_group
                         + local_out_channel) *
                            ((long long)kernel_d * kernel_h * kernel_w)
                        + ((long long)kd * kernel_h + kh) * kernel_w + kw;
                    sum += input[input_offset] * weight[weight_offset];
                }
            }
        }
    }

    output[index] = apply_epilogue(sum, bias[out_channel], add[index]);
}

torch::Tensor fused_conv_transpose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_pad_d, int output_pad_h, int output_pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda() &&
                bias.is_cuda() && add.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat,
                "all inputs must be float32");
    TORCH_CHECK(input.dim() == 5 && weight.dim() == 5 && add.dim() == 5,
                "input, weight, and add must be 5D");
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "input must be channels_last_3d");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous() &&
                add.is_contiguous(),
                "weight, bias, and add must be contiguous");
    TORCH_CHECK(groups > 0, "groups must be positive");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = (int)input.size(0);
    const int in_channels = (int)input.size(1);
    const int in_d = (int)input.size(2);
    const int in_h = (int)input.size(3);
    const int in_w = (int)input.size(4);

    TORCH_CHECK(in_channels % groups == 0, "invalid input channels/groups");
    const int in_channels_per_group = in_channels / groups;
    const int out_channels_per_group = (int)weight.size(1);
    const int out_channels = out_channels_per_group * groups;

    TORCH_CHECK(weight.size(0) == in_channels,
                "weight input-channel dimension does not match input");
    TORCH_CHECK(bias.numel() == out_channels,
                "bias size must match output channels");

    const int kernel_d = (int)weight.size(2);
    const int kernel_h = (int)weight.size(3);
    const int kernel_w = (int)weight.size(4);

    const int out_d = (in_d - 1) * stride_d - 2 * pad_d
                    + dilation_d * (kernel_d - 1) + output_pad_d + 1;
    const int out_h = (in_h - 1) * stride_h - 2 * pad_h
                    + dilation_h * (kernel_h - 1) + output_pad_h + 1;
    const int out_w = (in_w - 1) * stride_w - 2 * pad_w
                    + dilation_w * (kernel_w - 1) + output_pad_w + 1;

    TORCH_CHECK(add.size(0) == batch && add.size(1) == out_channels &&
                add.size(2) == out_d && add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape does not match transposed-convolution output");

    auto output = torch::empty(
        {batch, out_channels, out_d, out_h, out_w}, add.options());
    const long long total = output.numel();
    if (total == 0) return output;

    constexpr int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    fused_transpose_conv_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        in_d, in_h, in_w, in_channels,
        out_d, out_h, out_w, out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w,
        groups, in_channels_per_group, out_channels_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_conv_transpose = load_inline(
    name="fused_conv_transpose3d_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_transpose"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_channels_last = x.contiguous(
            memory_format=torch.channels_last_3d
        )

        stride_d, stride_h, stride_w = self.conv_transpose.stride
        pad_d, pad_h, pad_w = self.conv_transpose.padding
        output_pad_d, output_pad_h, output_pad_w = (
            self.conv_transpose.output_padding
        )
        dilation_d, dilation_h, dilation_w = self.conv_transpose.dilation

        return _fused_conv_transpose.fused_conv_transpose(
            x_channels_last,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            add_input,
            stride_d, stride_h, stride_w,
            pad_d, pad_h, pad_w,
            output_pad_d, output_pad_h, output_pad_w,
            dilation_d, dilation_h, dilation_w,
            self.conv_transpose.groups,
        )
