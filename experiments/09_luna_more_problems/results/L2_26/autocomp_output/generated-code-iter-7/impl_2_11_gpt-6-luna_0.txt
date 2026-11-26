import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_transpose_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_d,
    int64_t padding_h,
    int64_t padding_w,
    int64_t output_padding_d,
    int64_t output_padding_h,
    int64_t output_padding_w,
    int64_t dilation_d,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

torch::Tensor fused_conv_transpose_epilogue(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_d,
    int64_t padding_h,
    int64_t padding_w,
    int64_t output_padding_d,
    int64_t output_padding_h,
    int64_t output_padding_w,
    int64_t dilation_d,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    return fused_conv_transpose_epilogue_cuda(
        input, weight, bias, add,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        dilation_d, dilation_h, dilation_w, groups);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float epilogue(float conv_value, float add_value, float bias_value) {
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Each thread gathers the input/weight contributions for one output element,
// then applies bias, residual addition, and the original activation.
__global__ void fused_transpose3d_gather_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ add,
    float* __restrict__ output,
    int64_t total,
    int64_t batch_size,
    int64_t in_channels,
    int64_t in_d,
    int64_t in_h,
    int64_t in_w,
    int64_t out_channels,
    int64_t out_d,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_d,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_d,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_d,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups,
    int64_t cin_per_group,
    int64_t cout_per_group) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t out_spatial = out_d * out_h * out_w;
    const int64_t n = idx / (out_channels * out_spatial);
    const int64_t rem = idx - n * out_channels * out_spatial;
    const int64_t oc = rem / out_spatial;
    const int64_t out_s = rem - oc * out_spatial;

    const int64_t od = out_s / (out_h * out_w);
    const int64_t oh = (out_s / out_w) % out_h;
    const int64_t ow = out_s % out_w;

    const int64_t group = oc / cout_per_group;
    const int64_t oc_local = oc - group * cout_per_group;
    const int64_t ic_base = group * cin_per_group;

    float acc = 0.0f;

    for (int64_t kd = 0; kd < kernel_d; ++kd) {
        const int64_t id_num = od + padding_d - kd * dilation_d;
        if (id_num < 0 || id_num % stride_d != 0) {
            continue;
        }
        const int64_t id = id_num / stride_d;
        if (id >= in_d) {
            continue;
        }

        for (int64_t kh = 0; kh < kernel_h; ++kh) {
            const int64_t ih_num = oh + padding_h - kh * dilation_h;
            if (ih_num < 0 || ih_num % stride_h != 0) {
                continue;
            }
            const int64_t ih = ih_num / stride_h;
            if (ih >= in_h) {
                continue;
            }

            for (int64_t kw = 0; kw < kernel_w; ++kw) {
                const int64_t iw_num = ow + padding_w - kw * dilation_w;
                if (iw_num < 0 || iw_num % stride_w != 0) {
                    continue;
                }
                const int64_t iw = iw_num / stride_w;
                if (iw >= in_w) {
                    continue;
                }

                const int64_t input_base =
                    (((n * in_d + id) * in_h + ih) * in_w + iw) * in_channels;
                const int64_t weight_kernel_base =
                    (((oc_local * kernel_d + kd) * kernel_h + kh) * kernel_w + kw);

                for (int64_t ci = 0; ci < cin_per_group; ++ci) {
                    const int64_t ic = ic_base + ci;
                    const int64_t weight_offset =
                        (ic * cout_per_group * kernel_d * kernel_h * kernel_w) +
                        weight_kernel_base;
                    const int64_t input_offset = input_base + ic;
                    acc += input[input_offset] * weight[weight_offset];
                }
            }
        }
    }

    output[idx] = epilogue(acc, add[idx], bias[oc]);
}

torch::Tensor fused_conv_transpose_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_d,
    int64_t padding_h,
    int64_t padding_w,
    int64_t output_padding_d,
    int64_t output_padding_h,
    int64_t output_padding_w,
    int64_t dilation_d,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda() && add.is_cuda(),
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
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous() && add.is_contiguous(),
                "weight, bias, and add must be contiguous");
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device() &&
                input.device() == add.device(),
                "all inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch_size = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t in_d = input.size(2);
    const int64_t in_h = input.size(3);
    const int64_t in_w = input.size(4);

    const int64_t out_channels = weight.size(1) * groups;
    const int64_t kernel_d = weight.size(2);
    const int64_t kernel_h = weight.size(3);
    const int64_t kernel_w = weight.size(4);

    const int64_t out_d =
        (in_d - 1) * stride_d - 2 * padding_d +
        dilation_d * (kernel_d - 1) + output_padding_d + 1;
    const int64_t out_h =
        (in_h - 1) * stride_h - 2 * padding_h +
        dilation_h * (kernel_h - 1) + output_padding_h + 1;
    const int64_t out_w =
        (in_w - 1) * stride_w - 2 * padding_w +
        dilation_w * (kernel_w - 1) + output_padding_w + 1;

    TORCH_CHECK(weight.size(0) == in_channels,
                "weight input-channel dimension must match input");
    TORCH_CHECK(in_channels % groups == 0 && out_channels % groups == 0,
                "channels must be divisible by groups");
    TORCH_CHECK(bias.numel() == out_channels,
                "bias size must match output channels");
    TORCH_CHECK(add.size(0) == batch_size &&
                add.size(1) == out_channels &&
                add.size(2) == out_d &&
                add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape must match the transposed-convolution output");

    auto output = torch::empty(
        {batch_size, out_channels, out_d, out_h, out_w}, input.options());
    const int64_t total = output.numel();
    if (total == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int64_t blocks = (total + threads - 1) / threads;

    fused_transpose3d_gather_kernel<<<
        static_cast<unsigned int>(blocks),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        batch_size,
        in_channels,
        in_d,
        in_h,
        in_w,
        out_channels,
        out_d,
        out_h,
        out_w,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w,
        groups,
        in_channels / groups,
        out_channels / groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_conv_transpose = load_inline(
    name="fused_conv_transpose3d_epilogue_gather",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_transpose_epilogue"],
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
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv = self.conv_transpose
        return _fused_conv_transpose.fused_conv_transpose_epilogue(
            x_channels_last,
            conv.weight,
            conv.bias,
            add_input,
            conv.stride[0],
            conv.stride[1],
            conv.stride[2],
            conv.padding[0],
            conv.padding[1],
            conv.padding[2],
            conv.output_padding[0],
            conv.output_padding[1],
            conv.output_padding[2],
            conv.dilation[0],
            conv.dilation[1],
            conv.dilation[2],
            conv.groups,
        )
