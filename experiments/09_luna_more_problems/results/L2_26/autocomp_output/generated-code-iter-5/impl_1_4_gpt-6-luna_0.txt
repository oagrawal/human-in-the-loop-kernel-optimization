import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_conv_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t output_pad_d, int64_t output_pad_h, int64_t output_pad_w);

torch::Tensor fused_conv_epilogue(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t output_pad_d, int64_t output_pad_h, int64_t output_pad_w) {
    return fused_conv_epilogue_cuda(
        input, weight, bias, add,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w,
        output_pad_d, output_pad_h, output_pad_w);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float apply_epilogue(
    float conv_value, float bias_value, float add_value) {
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// A CTA handles 128 neighboring spatial positions and four output channels.
// The input value for each reduction element is reused across those channels.
__global__ void fused_transpose_conv_epilogue_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ add,
    float* __restrict__ out,
    long long batch_size,
    long long in_channels,
    long long out_channels,
    long long in_d, long long in_h, long long in_w,
    long long out_d, long long out_h, long long out_w,
    long long k_d, long long k_h, long long k_w,
    long long input_sn, long long input_sc,
    long long input_sd, long long input_sh, long long input_sw,
    long long weight_s0, long long weight_s1,
    long long weight_s2, long long weight_s3, long long weight_s4,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w) {

    const long long spatial_size = out_d * out_h * out_w;
    const long long s = (long long)blockIdx.x * 128 + threadIdx.x;
    const long long channel_base = (long long)blockIdx.y * 4;
    const long long n = blockIdx.z;

    if (s >= spatial_size || n >= batch_size) return;

    const long long od = s / (out_h * out_w);
    const long long oh = (s / out_w) % out_h;
    const long long ow = s % out_w;
    const int channels_this_tile =
        (int)((out_channels - channel_base) < 4
                  ? (out_channels - channel_base) : 4);

    float accum[4] = {0.f, 0.f, 0.f, 0.f};

    for (long long kd = 0; kd < k_d; ++kd) {
        const long long nd = od + pad_d - kd * dilation_d;
        if (nd < 0 || nd % stride_d != 0) continue;
        const long long id = nd / stride_d;
        if (id >= in_d) continue;

        for (long long kh = 0; kh < k_h; ++kh) {
            const long long nh = oh + pad_h - kh * dilation_h;
            if (nh < 0 || nh % stride_h != 0) continue;
            const long long ih = nh / stride_h;
            if (ih >= in_h) continue;

            for (long long kw = 0; kw < k_w; ++kw) {
                const long long nw = ow + pad_w - kw * dilation_w;
                if (nw < 0 || nw % stride_w != 0) continue;
                const long long iw = nw / stride_w;
                if (iw >= in_w) continue;

                const long long input_base =
                    n * input_sn + id * input_sd + ih * input_sh + iw * input_sw;
                const long long weight_kernel_offset =
                    kd * weight_s2 + kh * weight_s3 + kw * weight_s4;

                for (long long ic = 0; ic < in_channels; ++ic) {
                    const float x = input[input_base + ic * input_sc];
                    const long long weight_base =
                        ic * weight_s0 + channel_base * weight_s1 +
                        weight_kernel_offset;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (q < channels_this_tile) {
                            accum[q] += x * weight[weight_base + q * weight_s1];
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < channels_this_tile) {
            const long long c = channel_base + q;
            const long long offset = (n * out_channels + c) * spatial_size + s;
            out[offset] = apply_epilogue(accum[q], bias[c], add[offset]);
        }
    }
}

torch::Tensor fused_conv_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t output_pad_d, int64_t output_pad_h, int64_t output_pad_w) {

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
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device() &&
                input.device() == add.device(),
                "all inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const long long batch = input.size(0);
    const long long in_channels = input.size(1);
    const long long out_channels = weight.size(1);
    const long long in_d = input.size(2);
    const long long in_h = input.size(3);
    const long long in_w = input.size(4);
    const long long k_d = weight.size(2);
    const long long k_h = weight.size(3);
    const long long k_w = weight.size(4);

    TORCH_CHECK(weight.size(0) == in_channels,
                "weight input channels do not match input");
    TORCH_CHECK(bias.numel() == out_channels,
                "bias size must match output channels");

    const long long out_d =
        (in_d - 1) * stride_d - 2 * pad_d +
        dilation_d * (k_d - 1) + output_pad_d + 1;
    const long long out_h =
        (in_h - 1) * stride_h - 2 * pad_h +
        dilation_h * (k_h - 1) + output_pad_h + 1;
    const long long out_w =
        (in_w - 1) * stride_w - 2 * pad_w +
        dilation_w * (k_w - 1) + output_pad_w + 1;

    TORCH_CHECK(out_d >= 0 && out_h >= 0 && out_w >= 0,
                "invalid transposed convolution output shape");
    TORCH_CHECK(add.size(0) == batch && add.size(1) == out_channels &&
                add.size(2) == out_d && add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape does not match transposed convolution output");

    auto out = torch::empty(
        {batch, out_channels, out_d, out_h, out_w}, input.options());
    if (out.numel() == 0) return out;

    const long long spatial_size = out_d * out_h * out_w;
    const dim3 threads(128);
    const dim3 blocks(
        (unsigned int)((spatial_size + 127) / 128),
        (unsigned int)((out_channels + 3) / 4),
        (unsigned int)batch);

    fused_transpose_conv_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        batch, in_channels, out_channels,
        in_d, in_h, in_w, out_d, out_h, out_w,
        k_d, k_h, k_w,
        input.stride(0), input.stride(1),
        input.stride(2), input.stride(3), input.stride(4),
        weight.stride(0), weight.stride(1),
        weight.stride(2), weight.stride(3), weight.stride(4),
        (int)stride_d, (int)stride_h, (int)stride_w,
        (int)pad_d, (int)pad_h, (int)pad_w,
        (int)dilation_d, (int)dilation_h, (int)dilation_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_conv_epilogue = load_inline(
    name="fused_conv_transpose3d_epilogue_direct",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_epilogue"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
        return _fused_conv_epilogue.fused_conv_epilogue(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            add_input,
            *self.conv_transpose.stride,
            *self.conv_transpose.padding,
            *self.conv_transpose.dilation,
            *self.conv_transpose.output_padding,
        )
