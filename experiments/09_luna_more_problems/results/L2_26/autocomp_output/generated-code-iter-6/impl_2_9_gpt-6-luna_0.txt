import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_deconv_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups);

torch::Tensor fused_deconv_epilogue(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups) {
    return fused_deconv_epilogue_cuda(
        input, weight, bias, add,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        outpad_d, outpad_h, outpad_w,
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
#include <cstdint>

__global__ void fused_deconv_epilogue_kernel(
    const float* __restrict__ input,    // NDHWC
    const float* __restrict__ weight,   // [Cin, Cout/groups, KD, KH, KW]
    const float* __restrict__ bias,
    const float* __restrict__ add,      // NCDHW
    float* __restrict__ output,         // NCDHW
    long long batch_size,
    long long cin,
    long long cout,
    long long in_d, long long in_h, long long in_w,
    long long out_d, long long out_h, long long out_w,
    long long kd_size, long long kh_size, long long kw_size,
    long long stride_d, long long stride_h, long long stride_w,
    long long pad_d, long long pad_h, long long pad_w,
    long long dilation_d, long long dilation_h, long long dilation_w,
    long long groups,
    long long total_elements)
{
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }

    const long long spatial = out_d * out_h * out_w;
    const long long n = idx / (cout * spatial);
    const long long c = (idx / spatial) % cout;
    const long long out_s = idx % spatial;
    const long long oz = out_s / (out_h * out_w);
    const long long oy = (out_s / out_w) % out_h;
    const long long ox = out_s % out_w;

    const long long cout_per_group = cout / groups;
    const long long cin_per_group = cin / groups;
    const long long group = c / cout_per_group;
    const long long c_local = c - group * cout_per_group;
    const long long ic_start = group * cin_per_group;

    float acc = 0.0f;

    // Gather the input/kernel pairs that contribute to this output element.
    for (long long kz = 0; kz < kd_size; ++kz) {
        const long long iz_num = oz + pad_d - kz * dilation_d;
        if (iz_num < 0 || iz_num % stride_d != 0) {
            continue;
        }
        const long long iz = iz_num / stride_d;
        if (iz >= in_d) {
            continue;
        }

        for (long long ky = 0; ky < kh_size; ++ky) {
            const long long iy_num = oy + pad_h - ky * dilation_h;
            if (iy_num < 0 || iy_num % stride_h != 0) {
                continue;
            }
            const long long iy = iy_num / stride_h;
            if (iy >= in_h) {
                continue;
            }

            for (long long kx = 0; kx < kw_size; ++kx) {
                const long long ix_num = ox + pad_w - kx * dilation_w;
                if (ix_num < 0 || ix_num % stride_w != 0) {
                    continue;
                }
                const long long ix = ix_num / stride_w;
                if (ix >= in_w) {
                    continue;
                }

                const long long input_base =
                    (((n * in_d + iz) * in_h + iy) * in_w + ix) * cin;
                const long long kernel_base =
                    ((kz * kh_size + ky) * kw_size + kx);

                for (long long ic_local = 0;
                     ic_local < cin_per_group; ++ic_local) {
                    const long long ic = ic_start + ic_local;
                    const long long weight_offset =
                        ((ic * cout_per_group + c_local) *
                             kd_size * kh_size * kw_size) +
                        kernel_base;
                    acc = fmaf(input[input_base + ic],
                               weight[weight_offset],
                               acc);
                }
            }
        }
    }

    // Preserve the original epilogue operation order and expression.
    const float y = (acc + bias[c]) + add[idx];
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    output[idx] = y * (h * (1.0f / 6.0f));
}

torch::Tensor fused_deconv_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dilation_d, int64_t dilation_h, int64_t dilation_w,
    int64_t groups)
{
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
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device() &&
                input.device() == add.device(),
                "all tensors must be on the same device");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const long long batch_size = input.size(0);
    const long long cin = input.size(1);
    const long long in_d = input.size(2);
    const long long in_h = input.size(3);
    const long long in_w = input.size(4);
    const long long cout_per_group = weight.size(1);
    const long long cout = cout_per_group * groups;
    const long long kd_size = weight.size(2);
    const long long kh_size = weight.size(3);
    const long long kw_size = weight.size(4);

    TORCH_CHECK(cin == weight.size(0) && cin % groups == 0,
                "input channels do not match weight/groups");
    TORCH_CHECK(bias.numel() == cout,
                "bias size must match output channels");

    const long long out_d =
        (in_d - 1) * stride_d - 2 * pad_d +
        dilation_d * (kd_size - 1) + outpad_d + 1;
    const long long out_h =
        (in_h - 1) * stride_h - 2 * pad_h +
        dilation_h * (kh_size - 1) + outpad_h + 1;
    const long long out_w =
        (in_w - 1) * stride_w - 2 * pad_w +
        dilation_w * (kw_size - 1) + outpad_w + 1;

    TORCH_CHECK(add.size(0) == batch_size && add.size(1) == cout &&
                add.size(2) == out_d && add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape must match the transposed convolution output");

    auto output = torch::empty(
        {batch_size, cout, out_d, out_h, out_w}, input.options());
    const long long total_elements = output.numel();
    if (total_elements == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        (total_elements + threads - 1) / threads);

    fused_deconv_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, cin, cout,
        in_d, in_h, in_w,
        out_d, out_h, out_w,
        kd_size, kh_size, kw_size,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w,
        groups,
        total_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_deconv_epilogue = load_inline(
    name="fused_conv_transpose3d_epilogue_v1",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_deconv_epilogue"],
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
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_channels_last = x.contiguous(
            memory_format=torch.channels_last_3d
        )
        return _fused_deconv_epilogue.fused_deconv_epilogue(
            x_channels_last,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            add_input,
            *self.conv_transpose.stride,
            *self.conv_transpose.padding,
            *self.conv_transpose.output_padding,
            *self.conv_transpose.dilation,
            self.conv_transpose.groups,
        )
