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

__device__ __forceinline__ void decode_spatial(
    long long s,
    long long height,
    long long width,
    long long& d,
    long long& h,
    long long& w) {
    const long long hw = height * width;
    d = s / hw;
    const long long rem = s - d * hw;
    h = rem / width;
    w = rem - h * width;
}

__device__ __forceinline__ float hard_swish_epilogue(float conv_value,
                                                     float bias_value,
                                                     float add_value) {
    float y = conv_value + bias_value;
    y = y + add_value;
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Tiled transpose for channels-last convolution output. The convolution
// tensor is read using its actual strides; add is read directly using its
// strides, and the result is written in contiguous NCDHW order.
__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long depth,
    long long height,
    long long width,
    long long spatial,
    long long conv_s0,
    long long conv_s1,
    long long conv_s2,
    long long conv_s3,
    long long conv_s4,
    long long add_s0,
    long long add_s1,
    long long add_s2,
    long long add_s3,
    long long add_s4,
    bool conv_linear_channels_last,
    bool add_contiguous) {
    __shared__ float tile[32][33];

    const long long n = blockIdx.z;

    // Coalesced loads across channels.
    const long long in_channel = (long long)blockIdx.x * 32 + threadIdx.x;
    const long long in_spatial_base = (long long)blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long s = in_spatial_base + j * 8;
        if (s < spatial && in_channel < channels) {
            long long conv_offset;
            if (conv_linear_channels_last) {
                conv_offset = n * conv_s0 + s * channels + in_channel;
            } else {
                long long d, h, w;
                decode_spatial(s, height, width, d, h, w);
                conv_offset =
                    n * conv_s0 + in_channel * conv_s1 +
                    d * conv_s2 + h * conv_s3 + w * conv_s4;
            }
            tile[threadIdx.y + j * 8][threadIdx.x] = conv[conv_offset];
        }
    }

    __syncthreads();

    // Coalesced stores across spatial positions in contiguous NCDHW output.
    const long long out_spatial = (long long)blockIdx.y * 32 + threadIdx.x;
    const long long out_channel_base = (long long)blockIdx.x * 32 + threadIdx.y;

    long long d = 0, h = 0, w = 0;
    long long add_spatial_base = 0;
    if (out_spatial < spatial && !add_contiguous) {
        decode_spatial(out_spatial, height, width, d, h, w);
        add_spatial_base =
            n * add_s0 + d * add_s2 + h * add_s3 + w * add_s4;
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long c = out_channel_base + j * 8;
        if (out_spatial < spatial && c < channels) {
            const float conv_value = tile[threadIdx.x][threadIdx.y + j * 8];
            const long long out_idx =
                n * channels * spatial + c * spatial + out_spatial;
            const long long add_offset = add_contiguous
                ? out_idx
                : add_spatial_base + c * add_s1;

            out[out_idx] = hard_swish_epilogue(
                conv_value, bias[c], add[add_offset]);
        }
    }
}

// Direct output-order kernel for NCDHW convolution output, and a general
// stride-aware path for layouts that are neither contiguous NCDHW nor
// channels-last.
__global__ void fused_direct_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long total,
    long long channels,
    long long depth,
    long long height,
    long long width,
    long long spatial,
    long long conv_s0,
    long long conv_s1,
    long long conv_s2,
    long long conv_s3,
    long long conv_s4,
    long long add_s0,
    long long add_s1,
    long long add_s2,
    long long add_s3,
    long long add_s4,
    bool conv_contiguous,
    bool add_contiguous) {
    const long long idx =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const long long n = idx / (channels * spatial);
    const long long rem = idx - n * channels * spatial;
    const long long c = rem / spatial;
    const long long s = rem - c * spatial;

    float conv_value;
    if (conv_contiguous) {
        conv_value = conv[idx];
    } else {
        long long d, h, w;
        decode_spatial(s, height, width, d, h, w);
        const long long conv_offset =
            n * conv_s0 + c * conv_s1 +
            d * conv_s2 + h * conv_s3 + w * conv_s4;
        conv_value = conv[conv_offset];
    }

    float add_value;
    if (add_contiguous) {
        add_value = add[idx];
    } else {
        long long d, h, w;
        decode_spatial(s, height, width, d, h, w);
        const long long add_offset =
            n * add_s0 + c * add_s1 +
            d * add_s2 + h * add_s3 + w * add_s4;
        add_value = add[add_offset];
    }

    out[idx] = hard_swish_epilogue(conv_value, bias[c], add_value);
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.device() == add.device() &&
                conv.device() == bias.device(),
                "inputs must be on the same device");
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
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty(
        {batch_count, channels, depth, height, width}, add.options());

    if (batch_count == 0 || channels == 0 || spatial == 0) {
        return out;
    }

    const bool add_contiguous = add.is_contiguous();
    const bool conv_contiguous = conv.is_contiguous();
    const bool conv_channels_last =
        conv.is_contiguous(at::MemoryFormat::ChannelsLast3d);

    if (conv_contiguous) {
        const long long total = batch_count * channels * spatial;
        const int block = 256;
        const int grid = static_cast<int>((total + block - 1) / block);
        fused_direct_epilogue_kernel<<<
            grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                conv.data_ptr<float>(),
                add.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                total,
                channels,
                depth,
                height,
                width,
                spatial,
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                conv.stride(3),
                conv.stride(4),
                add.stride(0),
                add.stride(1),
                add.stride(2),
                add.stride(3),
                add.stride(4),
                true,
                add_contiguous);
    } else if (conv_channels_last) {
        const bool conv_linear_channels_last =
            conv.stride(1) == 1 &&
            conv.stride(4) == channels &&
            conv.stride(3) == width * channels &&
            conv.stride(2) == height * width * channels;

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
                depth,
                height,
                width,
                spatial,
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                conv.stride(3),
                conv.stride(4),
                add.stride(0),
                add.stride(1),
                add.stride(2),
                add.stride(3),
                add.stride(4),
                conv_linear_channels_last,
                add_contiguous);
    } else {
        const long long total = batch_count * channels * spatial;
        const int block = 256;
        const int grid = static_cast<int>((total + block - 1) / block);
        fused_direct_epilogue_kernel<<<
            grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                conv.data_ptr<float>(),
                add.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                total,
                channels,
                depth,
                height,
                width,
                spatial,
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                conv.stride(3),
                conv.stride(4),
                add.stride(0),
                add.stride(1),
                add.stride(2),
                add.stride(3),
                add.stride(4),
                false,
                add_contiguous);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_stride_aware_fused_epilogue",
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

        # The fused kernel consumes the original layouts directly.
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
