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
          "Fused convolution, bias, channel min, and tanh");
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
    int64_t total,
    int64_t cin,
    int64_t hin,
    int64_t win,
    int64_t cout,
    int64_t hout,
    int64_t wout,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t spatial = hout * wout;
    const int64_t n = idx / spatial;
    const int64_t pixel = idx - n * spatial;
    const int64_t oh = pixel / wout;
    const int64_t ow = pixel - oh * wout;

    const int64_t cin_per_group = cin / groups;
    const int64_t cout_per_group = cout / groups;
    float min_value = 0.0f;

    for (int64_t oc = 0; oc < cout; ++oc) {
        const int64_t group = oc / cout_per_group;
        const int64_t input_channel_start = group * cin_per_group;
        float acc = 0.0f;

        for (int64_t icg = 0; icg < cin_per_group; ++icg) {
            const int64_t ic = input_channel_start + icg;

            for (int64_t r = 0; r < kh; ++r) {
                const int64_t ih = oh * stride_h - pad_h + r * dilation_h;
                if (ih < 0 || ih >= hin) {
                    continue;
                }

                for (int64_t s = 0; s < kw; ++s) {
                    const int64_t iw = ow * stride_w - pad_w + s * dilation_w;
                    if (iw < 0 || iw >= win) {
                        continue;
                    }

                    const int64_t x_offset =
                        ((n * cin + ic) * hin + ih) * win + iw;
                    const int64_t w_offset =
                        ((oc * cin_per_group + icg) * kh + r) * kw + s;
                    acc = fmaf(x[x_offset], weight[w_offset], acc);
                }
            }
        }

        const float value = acc + bias[oc];
        min_value = (oc == 0) ? value : fminf(min_value, value);
    }

    out[idx] = tanhf(tanhf(min_value));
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
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "Inputs, weights, and bias must be contiguous");
    TORCH_CHECK(groups > 0 && stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "Invalid convolution parameters");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t cin = x.size(1);
    const int64_t hin = x.size(2);
    const int64_t win = x.size(3);
    const int64_t cout = weight.size(0);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);

    TORCH_CHECK(cin % groups == 0 && cout % groups == 0,
                "Input and output channels must be divisible by groups");
    TORCH_CHECK(weight.size(1) == cin / groups && bias.size(0) == cout,
                "Weight or bias shape is incompatible with input");

    const int64_t hout =
        (hin + 2 * pad_h - dilation_h * (kh - 1) - 1) / stride_h + 1;
    const int64_t wout =
        (win + 2 * pad_w - dilation_w * (kw - 1) - 1) / stride_w + 1;
    TORCH_CHECK(hout > 0 && wout > 0, "Invalid convolution output shape");

    auto out = torch::empty({n, 1, hout, wout}, x.options());
    const int64_t total = n * hout * wout;

    if (total == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        cin, hin, win,
        cout, hout, wout,
        kh, kw,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        groups);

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
        return _cuda_ops.fused_conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
