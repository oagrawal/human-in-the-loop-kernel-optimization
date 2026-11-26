import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    long long add_stride0,
    long long add_stride1,
    long long add_stride2,
    long long add_stride3,
    long long add_stride4);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    long long add_stride0,
    long long add_stride1,
    long long add_stride2,
    long long add_stride3,
    long long add_stride4) {
    return fused_epilogue_cuda(
        conv,
        add,
        bias,
        add_stride0,
        add_stride1,
        add_stride2,
        add_stride3,
        add_stride4);
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial,
    long long batch_count,
    long long depth,
    long long height,
    long long width,
    long long add_stride0,
    long long add_stride1,
    long long add_stride2,
    long long add_stride3,
    long long add_stride4)
{
    __shared__ float tile[32][33];

    const long long n = blockIdx.z;
    if (n >= batch_count) {
        return;
    }

    // Load coalesced across channels from channels-last conv storage.
    const long long in_channel = (long long)blockIdx.x * 32 + threadIdx.x;
    const long long in_spatial_base = (long long)blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long s = in_spatial_base + j * 8;
        if (s < spatial && in_channel < channels) {
            const long long idx = (n * spatial + s) * channels + in_channel;
            tile[threadIdx.y + j * 8][threadIdx.x] = conv[idx];
        }
    }

    __syncthreads();

    // Store coalesced across spatial positions in contiguous NCDHW output.
    const long long out_spatial = (long long)blockIdx.y * 32 + threadIdx.x;
    const long long out_channel_base = (long long)blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long c = out_channel_base + j * 8;
        if (out_spatial < spatial && c < channels) {
            float y = tile[threadIdx.x][threadIdx.y + j * 8];
            y = y + bias[c];

            const long long out_idx =
                n * channels * spatial + c * spatial + out_spatial;

            // Convert the flattened spatial index to logical (d, h, w)
            // coordinates, then address add using its actual tensor strides.
            const long long d = out_spatial / (height * width);
            const long long spatial_remainder = out_spatial - d * height * width;
            const long long h = spatial_remainder / width;
            const long long w = spatial_remainder - h * width;
            const long long add_idx =
                n * add_stride0 + c * add_stride1 +
                d * add_stride2 + h * add_stride3 + w * add_stride4;

            y = y + add[add_idx];

            const float h_swish =
                y * (fminf(fmaxf(y + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f));
            out[out_idx] = h_swish;
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    long long add_stride0,
    long long add_stride1,
    long long add_stride2,
    long long add_stride3,
    long long add_stride4) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.device() == add.device() &&
                conv.device() == bias.device(),
                "inputs must be on the same CUDA device");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.stride(1) == 1,
                "conv must use channels-last 3D storage");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_count = conv.size(0);
    const long long channels = conv.size(1);
    const long long depth = conv.size(2);
    const long long height = conv.size(3);
    const long long width = conv.size(4);
    const long long spatial = depth * height * width;

    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty_like(add, torch::MemoryFormat::Contiguous);
    if (batch_count == 0 || channels == 0 || spatial == 0) {
        return out;
    }

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial + 31) / 32),
        static_cast<unsigned int>(batch_count));

    fused_transpose_epilogue_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial,
            batch_count,
            depth,
            height,
            width,
            add_stride0,
            add_stride1,
            add_stride2,
            add_stride3,
            add_stride4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_fused_strided_add_epilogue",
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

        conv = conv.contiguous(memory_format=torch.channels_last_3d)

        return _fused_epilogue.fused_epilogue(
            conv,
            add_input,
            self.conv_transpose.bias,
            add_input.stride(0),
            add_input.stride(1),
            add_input.stride(2),
            add_input.stride(3),
            add_input.stride(4),
        )
