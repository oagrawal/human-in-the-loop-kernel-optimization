import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_transpose3d_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t out_pad_d, int64_t out_pad_h, int64_t out_pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups);

torch::Tensor fused_conv_transpose3d(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t out_pad_d, int64_t out_pad_h, int64_t out_pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups) {
    return fused_conv_transpose3d_cuda(
        x, weight, bias, add,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        out_pad_d, out_pad_h, out_pad_w,
        dilation_d, dilation_h, dilation_w,
        groups);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float fused_epilogue(
    float conv_value, float bias_value, float add_value) {
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Output-centric fused transposed convolution. Threads write consecutive
// NCDHW output elements; each thread accumulates the valid input/filter
// contributions for its output element, then applies the fused epilogue.
__global__ void fused_conv_transpose3d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ add,
    float* __restrict__ out,
    long long total,
    int in_channels,
    int out_channels,
    int in_d, int in_h, int in_w,
    int out_d, int out_h, int out_w,
    int k_d, int k_h, int k_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups,
    long long x_stride_n,
    long long x_stride_c,
    long long x_stride_d,
    long long x_stride_h,
    long long x_stride_w)
{
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int spatial_size = out_d * out_h * out_w;
    const int out_c = (int)((idx / spatial_size) % out_channels);
    const int batch = (int)(idx / ((long long)out_channels * spatial_size));
    const int out_spatial = (int)(idx % spatial_size);

    const int ow = out_spatial % out_w;
    const int oh = (out_spatial / out_w) % out_h;
    const int od = out_spatial / (out_w * out_h);

    const int out_channels_per_group = out_channels / groups;
    const int in_channels_per_group = in_channels / groups;
    const int group = out_c / out_channels_per_group;
    const int out_c_local = out_c - group * out_channels_per_group;
    const long long kernel_volume = (long long)k_d * k_h * k_w;

    float acc = 0.0f;

    // PyTorch ConvTranspose3d weights are laid out as
    // [in_channels, out_channels/groups, kD, kH, kW].
    for (int ic_local = 0; ic_local < in_channels_per_group; ++ic_local) {
        const int ic = group * in_channels_per_group + ic_local;
        const long long input_base =
            (long long)batch * x_stride_n + (long long)ic * x_stride_c;
        const long long weight_base =
            ((long long)ic * out_channels_per_group + out_c_local) *
            kernel_volume;

        for (int kd = 0; kd < k_d; ++kd) {
            const int d_num = od + pad_d - kd * dilation_d;
            if (d_num < 0 || d_num % stride_d != 0) continue;
            const int id = d_num / stride_d;
            if (id >= in_d) continue;

            for (int kh = 0; kh < k_h; ++kh) {
                const int h_num = oh + pad_h - kh * dilation_h;
                if (h_num < 0 || h_num % stride_h != 0) continue;
                const int ih = h_num / stride_h;
                if (ih >= in_h) continue;

                for (int kw = 0; kw < k_w; ++kw) {
                    const int w_num = ow + pad_w - kw * dilation_w;
                    if (w_num < 0 || w_num % stride_w != 0) continue;
                    const int iw = w_num / stride_w;
                    if (iw >= in_w) continue;

                    const long long input_offset =
                        input_base +
                        (long long)id * x_stride_d +
                        (long long)ih * x_stride_h +
                        (long long)iw * x_stride_w;
                    const long long weight_offset =
                        weight_base +
                        ((long long)kd * k_h + kh) * k_w + kw;

                    acc = fmaf(x[input_offset], weight[weight_offset], acc);
                }
            }
        }
    }

    out[idx] = fused_epilogue(acc, bias[out_c], add[idx]);
}

torch::Tensor fused_conv_transpose3d_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t out_pad_d, int64_t out_pad_h, int64_t out_pad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda() && add.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat,
                "all inputs must be float32");
    TORCH_CHECK(x.dim() == 5 && weight.dim() == 5 && add.dim() == 5,
                "x, weight, and add must be 5D");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous() &&
                add.is_contiguous(),
                "weight, bias, and add must be contiguous");
    TORCH_CHECK(groups > 0 && x.size(1) % groups == 0 &&
                weight.size(1) * groups > 0,
                "invalid groups");
    TORCH_CHECK(x.size(1) == weight.size(0),
                "input channels do not match weight");
    TORCH_CHECK(bias.numel() == weight.size(1) * groups,
                "bias size does not match output channels");
    TORCH_CHECK(x.device() == weight.device() &&
                x.device() == bias.device() &&
                x.device() == add.device(),
                "all inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = (int)x.size(0);
    const int in_channels = (int)x.size(1);
    const int in_d = (int)x.size(2);
    const int in_h = (int)x.size(3);
    const int in_w = (int)x.size(4);

    const int out_channels = (int)(weight.size(1) * groups);
    const int k_d = (int)weight.size(2);
    const int k_h = (int)weight.size(3);
    const int k_w = (int)weight.size(4);

    const int out_d = (in_d - 1) * (int)stride_d -
        2 * (int)pad_d + (int)dilation_d * (k_d - 1) +
        (int)out_pad_d + 1;
    const int out_h = (in_h - 1) * (int)stride_h -
        2 * (int)pad_h + (int)dilation_h * (k_h - 1) +
        (int)out_pad_h + 1;
    const int out_w = (in_w - 1) * (int)stride_w -
        2 * (int)pad_w + (int)dilation_w * (k_w - 1) +
        (int)out_pad_w + 1;

    TORCH_CHECK(out_d >= 0 && out_h >= 0 && out_w >= 0,
                "computed output dimensions must be nonnegative");
    TORCH_CHECK(add.size(0) == batch && add.size(1) == out_channels &&
                add.size(2) == out_d && add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape does not match transposed convolution output");

    auto out = torch::empty(
        {batch, out_channels, out_d, out_h, out_w}, x.options());
    const long long total = out.numel();
    if (total == 0) return out;

    constexpr int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);

    fused_conv_transpose3d_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        in_channels,
        out_channels,
        in_d, in_h, in_w,
        out_d, out_h, out_w,
        k_d, k_h, k_w,
        (int)stride_d, (int)stride_h, (int)stride_w,
        (int)pad_d, (int)pad_h, (int)pad_w,
        (int)dilation_d, (int)dilation_h, (int)dilation_w,
        (int)groups,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_conv_transpose3d = load_inline(
    name="fused_conv_transpose3d_epilogue_kernel",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_transpose3d"],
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
        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        dilation = self.conv_transpose.dilation

        return _fused_conv_transpose3d.fused_conv_transpose3d(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            add_input,
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            dilation[0], dilation[1], dilation[2],
            self.conv_transpose.groups,
        )
