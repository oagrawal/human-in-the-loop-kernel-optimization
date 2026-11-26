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

__device__ __forceinline__ long long add_offset(
    long long n,
    long long c,
    long long s,
    long long depth,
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

__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial,
    long long depth,
    long long height,
    long long width,
    long long add_stride_n,
    long long add_stride_c,
    long long add_stride_d,
    long long add_stride_h,
    long long add_stride_w,
    bool add_spatial_contiguous) {
    __shared__ float tile[64][33];

    const long long n = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const long long spatial_base = (long long)blockIdx.y * 64;
    const long long channel_in = (long long)blockIdx.x * 32 + tx * 4;

    // Each thread loads four channels at each of two spatial rows.
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int local_spatial = ty + row * 32;
        const long long spatial_in = spatial_base + local_spatial;

        if (spatial_in < spatial && channel_in < channels) {
            const long long input_idx =
                (n * spatial + spatial_in) * channels + channel_in;

            if ((channels & 3LL) == 0 && channel_in + 3 < channels) {
                const float4 v =
                    *reinterpret_cast<const float4*>(conv + input_idx);
                tile[local_spatial][tx * 4 + 0] = v.x;
                tile[local_spatial][tx * 4 + 1] = v.y;
                tile[local_spatial][tx * 4 + 2] = v.z;
                tile[local_spatial][tx * 4 + 3] = v.w;
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const long long c = channel_in + k;
                    if (c < channels) {
                        tile[local_spatial][tx * 4 + k] = conv[input_idx + k];
                    }
                }
            }
        }
    }

    __syncthreads();

    const long long channel_out = (long long)blockIdx.x * 32 + ty;
    const long long spatial_out0 = spatial_base + tx * 4;
    const long long spatial_out1 = spatial_out0 + 32;

    if (channel_out < channels) {
        const float b = bias[channel_out];

        if ((spatial & 3LL) == 0 && spatial_out0 + 3 < spatial) {
            const long long out_idx =
                n * channels * spatial + channel_out * spatial + spatial_out0;
            const float4 v = make_float4(
                tile[tx * 4 + 0][ty],
                tile[tx * 4 + 1][ty],
                tile[tx * 4 + 2][ty],
                tile[tx * 4 + 3][ty]);

            long long add_idx;
            if (add_spatial_contiguous) {
                add_idx = n * add_stride_n +
                          channel_out * add_stride_c + spatial_out0;
            } else {
                add_idx = add_offset(
                    n, channel_out, spatial_out0, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w);
            }

            const float a0 = add[add_idx];
            const float a1 = add_spatial_contiguous
                ? add[add_idx + 1]
                : add[add_offset(
                    n, channel_out, spatial_out0 + 1, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a2 = add_spatial_contiguous
                ? add[add_idx + 2]
                : add[add_offset(
                    n, channel_out, spatial_out0 + 2, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a3 = add_spatial_contiguous
                ? add[add_idx + 3]
                : add[add_offset(
                    n, channel_out, spatial_out0 + 3, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];

            const float4 result = make_float4(
                epilogue_value(v.x, b, a0),
                epilogue_value(v.y, b, a1),
                epilogue_value(v.z, b, a2),
                epilogue_value(v.w, b, a3));
            *reinterpret_cast<float4*>(out + out_idx) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long s = spatial_out0 + k;
                if (s < spatial) {
                    const long long out_idx =
                        n * channels * spatial + channel_out * spatial + s;
                    const long long add_idx = add_spatial_contiguous
                        ? n * add_stride_n + channel_out * add_stride_c + s
                        : add_offset(
                            n, channel_out, s, depth, height, width,
                            add_stride_n, add_stride_c, add_stride_d,
                            add_stride_h, add_stride_w);
                    out[out_idx] = epilogue_value(
                        tile[tx * 4 + k][ty], b, add[add_idx]);
                }
            }
        }

        if ((spatial & 3LL) == 0 && spatial_out1 + 3 < spatial) {
            const long long out_idx =
                n * channels * spatial + channel_out * spatial + spatial_out1;
            const float4 v = make_float4(
                tile[tx * 4 + 32][ty],
                tile[tx * 4 + 33][ty],
                tile[tx * 4 + 34][ty],
                tile[tx * 4 + 35][ty]);

            long long add_idx;
            if (add_spatial_contiguous) {
                add_idx = n * add_stride_n +
                          channel_out * add_stride_c + spatial_out1;
            } else {
                add_idx = add_offset(
                    n, channel_out, spatial_out1, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w);
            }

            const float a0 = add[add_idx];
            const float a1 = add_spatial_contiguous
                ? add[add_idx + 1]
                : add[add_offset(
                    n, channel_out, spatial_out1 + 1, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a2 = add_spatial_contiguous
                ? add[add_idx + 2]
                : add[add_offset(
                    n, channel_out, spatial_out1 + 2, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a3 = add_spatial_contiguous
                ? add[add_idx + 3]
                : add[add_offset(
                    n, channel_out, spatial_out1 + 3, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];

            const float4 result = make_float4(
                epilogue_value(v.x, b, a0),
                epilogue_value(v.y, b, a1),
                epilogue_value(v.z, b, a2),
                epilogue_value(v.w, b, a3));
            *reinterpret_cast<float4*>(out + out_idx) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long s = spatial_out1 + k;
                if (s < spatial) {
                    const long long out_idx =
                        n * channels * spatial + channel_out * spatial + s;
                    const long long add_idx = add_spatial_contiguous
                        ? n * add_stride_n + channel_out * add_stride_c + s
                        : add_offset(
                            n, channel_out, s, depth, height, width,
                            add_stride_n, add_stride_c, add_stride_d,
                            add_stride_h, add_stride_w);
                    out[out_idx] = epilogue_value(
                        tile[tx * 4 + k + 32][ty], b, add[add_idx]);
                }
            }
        }
    }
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

    const long long add_stride_n = add.stride(0);
    const long long add_stride_c = add.stride(1);
    const long long add_stride_d = add.stride(2);
    const long long add_stride_h = add.stride(3);
    const long long add_stride_w = add.stride(4);

    const bool add_spatial_contiguous =
        add_stride_w == 1 &&
        add_stride_h == width &&
        add_stride_d == height * width;

    const dim3 block(8, 32);
    const dim3 grid(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial + 63) / 64),
        static_cast<unsigned int>(batch_count));

    fused_transpose_epilogue_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial,
            depth,
            height,
            width,
            add_stride_n,
            add_stride_c,
            add_stride_d,
            add_stride_h,
            add_stride_w,
            add_spatial_contiguous);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_strided_add_epilogue_64",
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
            conv, add_input, self.conv_transpose.bias
        )
