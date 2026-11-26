import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_transpose3d_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dil_d, int64_t dil_h, int64_t dil_w);

torch::Tensor fused_transpose3d_epilogue(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dil_d, int64_t dil_h, int64_t dil_w) {
    return fused_transpose3d_epilogue_cuda(
        input, weight, bias, add,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        outpad_d, outpad_h, outpad_w,
        dil_d, dil_h, dil_w);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_transpose3d_epilogue_kernel(
    const float* __restrict__ input,   // NDHWC
    const float* __restrict__ weight,  // [in_channels, out_channels, kD, kH, kW]
    const float* __restrict__ bias,
    const float* __restrict__ add,     // NCDHW
    float* __restrict__ output,        // NCDHW
    long long batch_size,
    long long in_channels,
    long long out_channels,
    long long in_d, long long in_h, long long in_w,
    long long out_d, long long out_h, long long out_w,
    long long k_d, long long k_h, long long k_w,
    long long stride_d, long long stride_h, long long stride_w,
    long long pad_d, long long pad_h, long long pad_w,
    long long dil_d, long long dil_h, long long dil_w,
    long long total)
{
    const long long spatial = out_d * out_h * out_w;

    for (long long index =
             static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<long long>(blockDim.x) * gridDim.x) {
        const long long out_s = index % spatial;
        const long long out_c = (index / spatial) % out_channels;
        const long long n = index / (spatial * out_channels);

        const long long od = out_s / (out_h * out_w);
        const long long oh = (out_s / out_w) % out_h;
        const long long ow = out_s % out_w;

        float conv_value = 0.0f;

        // Gather the input locations that contribute to this output element.
        for (long long kd = 0; kd < k_d; ++kd) {
            const long long nd = od + pad_d - kd * dil_d;
            if (nd < 0 || nd % stride_d != 0) continue;
            const long long id = nd / stride_d;
            if (id >= in_d) continue;

            for (long long kh = 0; kh < k_h; ++kh) {
                const long long nh = oh + pad_h - kh * dil_h;
                if (nh < 0 || nh % stride_h != 0) continue;
                const long long ih = nh / stride_h;
                if (ih >= in_h) continue;

                for (long long kw = 0; kw < k_w; ++kw) {
                    const long long nw = ow + pad_w - kw * dil_w;
                    if (nw < 0 || nw % stride_w != 0) continue;
                    const long long iw = nw / stride_w;
                    if (iw >= in_w) continue;

                    const long long input_base =
                        (((n * in_d + id) * in_h + ih) * in_w + iw)
                        * in_channels;

                    for (long long ic = 0; ic < in_channels; ++ic) {
                        const long long weight_offset =
                            (((ic * out_channels + out_c) * k_d + kd)
                                * k_h + kh) * k_w + kw;
                        conv_value = fmaf(
                            input[input_base + ic],
                            weight[weight_offset],
                            conv_value);
                    }
                }
            }
        }

        float y = (conv_value + bias[out_c]) + add[index];
        float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        output[index] = y * (h * (1.0f / 6.0f));
    }
}

torch::Tensor fused_transpose3d_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    int64_t outpad_d, int64_t outpad_h, int64_t outpad_w,
    int64_t dil_d, int64_t dil_h, int64_t dil_w)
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
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device() &&
                input.device() == add.device(),
                "all inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const long long n = input.size(0);
    const long long in_c = input.size(1);
    const long long in_d = input.size(2);
    const long long in_h = input.size(3);
    const long long in_w = input.size(4);

    const long long out_c = weight.size(1);
    const long long k_d = weight.size(2);
    const long long k_h = weight.size(3);
    const long long k_w = weight.size(4);

    const long long out_d =
        (in_d - 1) * stride_d - 2 * pad_d + dil_d * (k_d - 1) + outpad_d + 1;
    const long long out_h =
        (in_h - 1) * stride_h - 2 * pad_h + dil_h * (k_h - 1) + outpad_h + 1;
    const long long out_w =
        (in_w - 1) * stride_w - 2 * pad_w + dil_w * (k_w - 1) + outpad_w + 1;

    TORCH_CHECK(bias.numel() == out_c, "bias size must match output channels");
    TORCH_CHECK(add.size(0) == n && add.size(1) == out_c &&
                add.size(2) == out_d && add.size(3) == out_h &&
                add.size(4) == out_w,
                "add shape must match the transposed convolution output");

    auto output = torch::empty(
        {n, out_c, out_d, out_h, out_w}, input.options());

    const long long total = n * out_c * out_d * out_h * out_w;
    if (total == 0) return output;

    constexpr int threads = 256;
    const long long needed_blocks = (total + threads - 1) / threads;
    const unsigned int blocks = static_cast<unsigned int>(
        needed_blocks > 65535 ? 65535 : needed_blocks);

    fused_transpose3d_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        output.data_ptr<float>(),
        n, in_c, out_c,
        in_d, in_h, in_w,
        out_d, out_h, out_w,
        k_d, k_h, k_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dil_d, dil_h, dil_w,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_transpose3d = load_inline(
    name="fused_transpose3d_epilogue_kernel_v1",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_transpose3d_epilogue"],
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
        x_channels_last = x.contiguous(
            memory_format=torch.channels_last_3d
        )
        conv = self.conv_transpose
        return _fused_transpose3d.fused_transpose3d_epilogue(
            x_channels_last,
            conv.weight,
            conv.bias,
            add_input,
            *conv.stride,
            *conv.padding,
            *conv.output_padding,
            *conv.dilation,
        )
