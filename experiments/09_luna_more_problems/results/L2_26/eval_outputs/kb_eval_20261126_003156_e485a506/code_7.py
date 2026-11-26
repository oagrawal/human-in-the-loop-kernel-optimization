import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    return fused_epilogue_cuda(conv, add, bias);
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epilogue_value(
    float conv_value, float bias_value, float add_value) {
    float y = conv_value + bias_value;
    y = y + add_value;
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__device__ __forceinline__ long long spatial_offset(
    long long n,
    long long c,
    long long s,
    long long height,
    long long width,
    long long stride_n,
    long long stride_c,
    long long stride_d,
    long long stride_h,
    long long stride_w) {
    const long long d = s / (height * width);
    const long long rem = s - d * height * width;
    const long long h = rem / width;
    const long long w = rem - h * width;
    return n * stride_n + c * stride_c +
           d * stride_d + h * stride_h + w * stride_w;
}

__global__ void fused_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long total,
    long long channels,
    long long spatial,
    long long height,
    long long width,
    long long conv_stride_n,
    long long conv_stride_c,
    long long conv_stride_d,
    long long conv_stride_h,
    long long conv_stride_w,
    long long add_stride_n,
    long long add_stride_c,
    long long add_stride_d,
    long long add_stride_h,
    long long add_stride_w,
    bool conv_contiguous,
    bool conv_spatial_contiguous,
    bool add_contiguous,
    bool add_spatial_contiguous) {
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const long long channel = (idx / spatial) % channels;
    const long long n = idx / (channels * spatial);
    const long long s = idx - (n * channels + channel) * spatial;

    long long conv_idx;
    if (conv_contiguous) {
        conv_idx = idx;
    } else if (conv_spatial_contiguous) {
        conv_idx = n * conv_stride_n + channel * conv_stride_c + s;
    } else {
        conv_idx = spatial_offset(
            n, channel, s, height, width,
            conv_stride_n, conv_stride_c, conv_stride_d,
            conv_stride_h, conv_stride_w);
    }

    long long add_idx;
    if (add_contiguous) {
        add_idx = idx;
    } else if (add_spatial_contiguous) {
        add_idx = n * add_stride_n + channel * add_stride_c + s;
    } else {
        add_idx = spatial_offset(
            n, channel, s, height, width,
            add_stride_n, add_stride_c, add_stride_d,
            add_stride_h, add_stride_w);
    }

    out[idx] = epilogue_value(conv[conv_idx], bias[channel], add[add_idx]);
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5,
                "conv and add must be 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(),
                "input shapes must match");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_count = conv.size(0);
    const long long channels = conv.size(1);
    const long long depth = conv.size(2);
    const long long height = conv.size(3);
    const long long width = conv.size(4);
    const long long spatial = depth * height * width;
    const long long total = batch_count * channels * spatial;

    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty_like(add, torch::MemoryFormat::Contiguous);
    if (total == 0) {
        return out;
    }

    const long long conv_stride_n = conv.stride(0);
    const long long conv_stride_c = conv.stride(1);
    const long long conv_stride_d = conv.stride(2);
    const long long conv_stride_h = conv.stride(3);
    const long long conv_stride_w = conv.stride(4);

    const long long add_stride_n = add.stride(0);
    const long long add_stride_c = add.stride(1);
    const long long add_stride_d = add.stride(2);
    const long long add_stride_h = add.stride(3);
    const long long add_stride_w = add.stride(4);

    const bool conv_spatial_contiguous =
        conv_stride_w == 1 &&
        conv_stride_h == width &&
        conv_stride_d == height * width;
    const bool add_spatial_contiguous =
        add_stride_w == 1 &&
        add_stride_h == width &&
        add_stride_d == height * width;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            channels,
            spatial,
            height,
            width,
            conv_stride_n,
            conv_stride_c,
            conv_stride_d,
            conv_stride_h,
            conv_stride_w,
            add_stride_n,
            add_stride_c,
            add_stride_d,
            add_stride_h,
            add_stride_w,
            conv.is_contiguous(),
            conv_spatial_contiguous,
            add.is_contiguous(),
            add_spatial_contiguous);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_direct_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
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

        with torch.no_grad():
            self.conv_transpose.weight.data = (
                self.conv_transpose.weight.data.contiguous(
                    memory_format=torch.channels_last_3d
                )
            )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)

        conv = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )

        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
