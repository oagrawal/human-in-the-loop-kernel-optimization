import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv_transpose3d_fused_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t padding_d, int64_t padding_h, int64_t padding_w,
    int64_t output_padding_d, int64_t output_padding_h, int64_t output_padding_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w);

torch::Tensor conv_transpose3d_fused(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t padding_d, int64_t padding_h, int64_t padding_w,
    int64_t output_padding_d, int64_t output_padding_h, int64_t output_padding_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w) {
    return conv_transpose3d_fused_cuda(
        x, weight, add, bias,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        dilation_d, dilation_h, dilation_w);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__global__ void conv_transpose3d_fused_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long batch,
    long long in_channels,
    long long in_d, long long in_h, long long in_w,
    long long out_channels,
    long long out_d, long long out_h, long long out_w,
    long long kernel_d, long long kernel_h, long long kernel_w,
    long long stride_d, long long stride_h, long long stride_w,
    long long padding_d, long long padding_h, long long padding_w,
    long long dilation_d, long long dilation_h, long long dilation_w,
    long long xs_n, long long xs_c, long long xs_d, long long xs_h, long long xs_w,
    long long ws_0, long long ws_1, long long ws_2, long long ws_3, long long ws_4,
    long long as_n, long long as_c, long long as_d, long long as_h, long long as_w,
    long long total)
{
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // Output is stored in channels-last-3D physical order.
    long long t = idx;
    const long long oc = t % out_channels;
    t /= out_channels;
    const long long ow = t % out_w;
    t /= out_w;
    const long long oh = t % out_h;
    t /= out_h;
    const long long od = t % out_d;
    const long long n = t / out_d;

    float acc = 0.0f;

    // Gather the input/kernel pairs contributing to this transposed-convolution
    // output element.
    for (long long kd = 0; kd < kernel_d; ++kd) {
        const long long nd = od + padding_d - kd * dilation_d;
        if (nd % stride_d != 0) continue;
        const long long id = nd / stride_d;
        if (id < 0 || id >= in_d) continue;

        for (long long kh = 0; kh < kernel_h; ++kh) {
            const long long nh = oh + padding_h - kh * dilation_h;
            if (nh % stride_h != 0) continue;
            const long long ih = nh / stride_h;
            if (ih < 0 || ih >= in_h) continue;

            for (long long kw = 0; kw < kernel_w; ++kw) {
                const long long nw = ow + padding_w - kw * dilation_w;
                if (nw % stride_w != 0) continue;
                const long long iw = nw / stride_w;
                if (iw < 0 || iw >= in_w) continue;

                const long long input_base =
                    n * xs_n + id * xs_d + ih * xs_h + iw * xs_w;
                const long long weight_base =
                    kd * ws_2 + kh * ws_3 + kw * ws_4 + oc * ws_1;

                for (long long ic = 0; ic < in_channels; ++ic) {
                    const float xv = x[input_base + ic * xs_c];
                    const float wv = weight[ic * ws_0 + weight_base];
                    acc = fmaf(xv, wv, acc);
                }
            }
        }
    }

    const long long add_offset =
        n * as_n + oc * as_c + od * as_d + oh * as_h + ow * as_w;
    const float y = (acc + bias[oc]) + add[add_offset];
    out[idx] = activate_value(y);
}

torch::Tensor conv_transpose3d_fused_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t padding_d, int64_t padding_h, int64_t padding_w,
    int64_t output_padding_d, int64_t output_padding_h, int64_t output_padding_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.dim() == 5 && weight.dim() == 5 && add.dim() == 5,
                "inputs must be 5D tensors");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const long long batch = x.size(0);
    const long long in_channels = x.size(1);
    const long long in_d = x.size(2);
    const long long in_h = x.size(3);
    const long long in_w = x.size(4);

    const long long out_channels = weight.size(1);
    const long long kernel_d = weight.size(2);
    const long long kernel_h = weight.size(3);
    const long long kernel_w = weight.size(4);

    const long long out_d =
        (in_d - 1) * stride_d - 2 * padding_d +
        dilation_d * (kernel_d - 1) + output_padding_d + 1;
    const long long out_h =
        (in_h - 1) * stride_h - 2 * padding_h +
        dilation_h * (kernel_h - 1) + output_padding_h + 1;
    const long long out_w =
        (in_w - 1) * stride_w - 2 * padding_w +
        dilation_w * (kernel_w - 1) + output_padding_w + 1;

    TORCH_CHECK(add.size(0) == batch &&
                add.size(1) == out_channels &&
                add.size(2) == out_d &&
                add.size(3) == out_h &&
                add.size(4) == out_w,
                "residual shape must match the convolution output");
    TORCH_CHECK(bias.numel() == out_channels, "bias size must match output channels");

    auto out = at::empty(
        {batch, out_channels, out_d, out_h, out_w},
        x.options(),
        c10::MemoryFormat::ChannelsLast3d);

    const long long total = batch * out_d * out_h * out_w * out_channels;
    if (total == 0) return out;

    constexpr int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);

    conv_transpose3d_fused_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch, in_channels,
        in_d, in_h, in_w,
        out_channels, out_d, out_h, out_w,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4),
        weight.stride(0), weight.stride(1), weight.stride(2),
        weight.stride(3), weight.stride(4),
        add.stride(0), add.stride(1), add.stride(2), add.stride(3), add.stride(4),
        total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_conv_transpose3d = load_inline(
    name="fused_conv_transpose3d_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["conv_transpose3d_fused"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
        self.conv_transpose.weight.data = (
            self.conv_transpose.weight.detach().contiguous(
                memory_format=torch.channels_last_3d
            )
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = self.conv_transpose

        return _fused_conv_transpose3d.conv_transpose3d_fused(
            x_cl,
            conv.weight,
            add_input,
            conv.bias,
            conv.stride[0], conv.stride[1], conv.stride[2],
            conv.padding[0], conv.padding[1], conv.padding[2],
            conv.output_padding[0], conv.output_padding[1], conv.output_padding[2],
            conv.dilation[0], conv.dilation[1], conv.dilation[2],
        )
