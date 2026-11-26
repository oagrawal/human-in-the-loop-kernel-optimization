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

// The convolution input is contiguous in channels_last_3d order. Each tile
// is read with channels contiguous, transposed through shared memory, then
// written with spatial positions contiguous in NCHW order.
__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial) {
    __shared__ float tile[32][33];

    const int tx = threadIdx.x;  // channel on load, spatial on store
    const int ty = threadIdx.y;
    const long long n = blockIdx.z;

    // Load a 32x32 tile from [spatial, channels]. Threads in each warp
    // access adjacent channels.
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const long long s = (long long)blockIdx.x * 32 + ty + r * 8;
        const long long c = (long long)blockIdx.y * 32 + tx;
        float v = 0.0f;
        if (s < spatial && c < channels) {
            v = conv[(n * spatial + s) * channels + c];
        }
        tile[ty + r * 8][tx] = v;
    }

    __syncthreads();

    // Read the transposed tile and write NCHW output. Spatial positions are
    // contiguous across each warp for both the add input and output.
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const long long c = (long long)blockIdx.y * 32 + ty + r * 8;
        const long long s = (long long)blockIdx.x * 32 + tx;
        if (s < spatial && c < channels) {
            const float cv = tile[tx][ty + r * 8];
            const long long idx = (n * channels + c) * spatial + s;
            out[idx] = epilogue_value(cv, add[idx], bias[c]);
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
                "conv must be contiguous in channels_last_3d format");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");
    TORCH_CHECK(channels > 0 && spatial > 0, "invalid output dimensions");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long batch = conv.size(0);
    auto out = torch::empty(add.sizes(), add.options());

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((spatial + 31) / 32),
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>(batch));

    fused_transpose_epilogue_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_fused_epilogue",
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
        self.conv_transpose.to(memory_format=torch.channels_last_3d)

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
        conv = conv.contiguous(memory_format=torch.channels_last_3d)

        add_input = add_input.contiguous()
        spatial = conv.shape[2] * conv.shape[3] * conv.shape[4]
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_bias, conv.shape[1], spatial
        )
