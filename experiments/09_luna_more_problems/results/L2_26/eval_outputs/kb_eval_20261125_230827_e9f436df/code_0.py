import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial) {
    return fused_epilogue_cuda(conv, add, bias, channels, spatial);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epilogue_value(
    float conv, float add, float bias) {
    float y = (conv + bias) + add;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// conv and out are physically NDHWC (channels_last_3d); add remains NCDHW.
__device__ __forceinline__ float apply_at(
    const float* conv,
    const float* add,
    const float* bias,
    long long i,
    long long channels,
    long long spatial) {
    const long long c = i % channels;
    const long long sample_spatial = i / channels;
    const long long s = sample_spatial % spatial;
    const long long batch = sample_spatial / spatial;
    const long long add_i = (batch * channels + c) * spatial + s;
    return epilogue_value(conv[i], add[add_i], bias[c]);
}

__global__ void fused_epilogue_kernel(
    const float4* __restrict__ conv4,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float4* __restrict__ out4,
    long long n,
    long long nvec,
    long long channels,
    long long spatial) {
    const long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (v < nvec) {
        const float4 a = conv4[v];
        const long long i = v * 4;
        float4 r;
        r.x = apply_at(reinterpret_cast<const float*>(conv4), add, bias,
                       i + 0, channels, spatial);
        r.y = apply_at(reinterpret_cast<const float*>(conv4), add, bias,
                       i + 1, channels, spatial);
        r.z = apply_at(reinterpret_cast<const float*>(conv4), add, bias,
                       i + 2, channels, spatial);
        r.w = apply_at(reinterpret_cast<const float*>(conv4), add, bias,
                       i + 3, channels, spatial);
        // Keep the vector load explicit; its values are also the conv inputs.
        r.x = epilogue_value(a.x, add[((i + 0) / channels / spatial) *
                              channels * spatial +
                              ((i + 0) % channels) * spatial +
                              (((i + 0) / channels) % spatial)],
                             bias[(i + 0) % channels]);
        r.y = epilogue_value(a.y, add[((i + 1) / channels / spatial) *
                              channels * spatial +
                              ((i + 1) % channels) * spatial +
                              (((i + 1) / channels) % spatial)],
                             bias[(i + 1) % channels]);
        r.z = epilogue_value(a.z, add[((i + 2) / channels / spatial) *
                              channels * spatial +
                              ((i + 2) % channels) * spatial +
                              (((i + 2) / channels) % spatial)],
                             bias[(i + 2) % channels]);
        r.w = epilogue_value(a.w, add[((i + 3) / channels / spatial) *
                              channels * spatial +
                              ((i + 3) % channels) * spatial +
                              (((i + 3) / channels) % spatial)],
                             bias[(i + 3) % channels]);
        out4[v] = r;
    }

    // Handle a final one to three scalar elements.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float* conv = reinterpret_cast<const float*>(conv4);
        float* out = reinterpret_cast<float*>(out4);
        for (long long i = nvec * 4; i < n; ++i) {
            out[i] = apply_at(conv, add, bias, i, channels, spatial);
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels,
    int64_t spatial) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must use channels_last_3d");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");
    TORCH_CHECK(channels > 0 && spatial > 0, "invalid output dimensions");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.numel();
    auto out = torch::empty_like(conv, torch::MemoryFormat::Preserve);

    const long long nvec = n / 4;
    constexpr int threads = 256;
    int blocks = static_cast<int>((nvec + threads - 1) / threads);
    if (blocks < 1) {
        blocks = 1;
    }

    fused_epilogue_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(conv.data_ptr<float>()),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        n,
        nvec,
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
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
            bias=False,
        )

        # Store the transposed-convolution weights in channels_last_3d format.
        self.conv_transpose.weight.data = self.conv_transpose.weight.data.contiguous(
            memory_format=torch.channels_last_3d
        )

        kernel_dims = (
            (kernel_size,) * 3
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        fan_in = out_channels * math.prod(kernel_dims)
        bound = 1.0 / math.sqrt(fan_in)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        nn.init.uniform_(self.conv_bias, -bound, bound)

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv = self.conv_transpose(x)
        spatial = conv.shape[2] * conv.shape[3] * conv.shape[4]
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_bias, conv.shape[1], spatial
        )
