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
    __shared__ float tile[32][33];

    const long long n = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const long long spatial_in = (long long)blockIdx.y * 32 + ty;
    const long long channel_in = (long long)blockIdx.x * 32 + tx * 4;

    if (spatial_in < spatial && channel_in < channels) {
        const long long input_idx =
            (n * spatial + spatial_in) * channels + channel_in;

        if ((channels & 3LL) == 0 && channel_in + 3 < channels) {
            const float4 v =
                *reinterpret_cast<const float4*>(conv + input_idx);
            tile[ty][tx * 4 + 0] = v.x;
            tile[ty][tx * 4 + 1] = v.y;
            tile[ty][tx * 4 + 2] = v.z;
            tile[ty][tx * 4 + 3] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long c = channel_in + k;
                if (c < channels) {
                    tile[ty][c - (long long)blockIdx.x * 32] =
                        conv[input_idx + k];
                }
            }
        }
    }

    __syncthreads();

    const long long channel_out = (long long)blockIdx.x * 32 + ty;
    const long long spatial_out = (long long)blockIdx.y * 32 + tx * 4;

    if (channel_out < channels) {
        const float b = bias[channel_out];

        if ((spatial & 3LL) == 0 && spatial_out + 3 < spatial) {
            const long long out_idx =
                n * channels * spatial + channel_out * spatial + spatial_out;

            const float4 v = make_float4(
                tile[tx * 4 + 0][ty],
                tile[tx * 4 + 1][ty],
                tile[tx * 4 + 2][ty],
                tile[tx * 4 + 3][ty]);

            long long add_idx;
            if (add_spatial_contiguous) {
                add_idx = n * add_stride_n +
                          channel_out * add_stride_c + spatial_out;
            } else {
                add_idx = add_offset(
                    n, channel_out, spatial_out, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w);
            }

            const float a0 = add[add_idx];
            const float a1 = add_spatial_contiguous
                ? add[add_idx + 1]
                : add[add_offset(
                    n, channel_out, spatial_out + 1, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a2 = add_spatial_contiguous
                ? add[add_idx + 2]
                : add[add_offset(
                    n, channel_out, spatial_out + 2, depth, height, width,
                    add_stride_n, add_stride_c, add_stride_d,
                    add_stride_h, add_stride_w)];
            const float a3 = add_spatial_contiguous
                ? add[add_idx + 3]
                : add[add_offset(
                    n, channel_out, spatial_out + 3, depth, height, width,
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
                const long long s = spatial_out + k;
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


_FUSED_EPILOGUE = load_inline(
    name="conv_transpose3d_strided_add_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
    verbose=False,
)


_DECONV_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor implicit_deconv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t sd, int64_t sh, int64_t sw,
    int64_t pd, int64_t ph, int64_t pw,
    int64_t dd, int64_t dh, int64_t dw,
    int64_t opd, int64_t oph, int64_t opw);

torch::Tensor implicit_deconv(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t sd, int64_t sh, int64_t sw,
    int64_t pd, int64_t ph, int64_t pw,
    int64_t dd, int64_t dh, int64_t dw,
    int64_t opd, int64_t oph, int64_t opw) {
    return implicit_deconv_cuda(
        x, weight, sd, sh, sw, pd, ph, pw, dd, dh, dw, opd, oph, opw);
}
"""


_DECONV_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__device__ __forceinline__ float load_implicit_input(
    const float* __restrict__ x,
    long long row,
    long long reduction_index,
    long long total_rows,
    long long out_spatial,
    long long in_channels,
    long long in_depth,
    long long in_height,
    long long in_width,
    long long out_depth,
    long long out_height,
    long long out_width,
    long long kernel_depth,
    long long kernel_height,
    long long kernel_width,
    long long stride_d,
    long long stride_h,
    long long stride_w,
    long long pad_d,
    long long pad_h,
    long long pad_w,
    long long dilation_d,
    long long dilation_h,
    long long dilation_w,
    long long x_stride_n,
    long long x_stride_c,
    long long x_stride_d,
    long long x_stride_h,
    long long x_stride_w) {
    if (row >= total_rows) {
        return 0.0f;
    }

    const long long kernel_volume =
        kernel_depth * kernel_height * kernel_width;
    const long long input_channel = reduction_index / kernel_volume;
    const long long kernel_index = reduction_index % kernel_volume;

    const long long kw = kernel_index % kernel_width;
    const long long kh = (kernel_index / kernel_width) % kernel_height;
    const long long kd = kernel_index / (kernel_width * kernel_height);

    const long long batch = row / out_spatial;
    const long long out_s = row - batch * out_spatial;
    const long long out_w = out_s % out_width;
    const long long out_h = (out_s / out_width) % out_height;
    const long long out_d = out_s / (out_width * out_height);

    const long long numerator_d = out_d + pad_d - kd * dilation_d;
    const long long numerator_h = out_h + pad_h - kh * dilation_h;
    const long long numerator_w = out_w + pad_w - kw * dilation_w;

    if (numerator_d % stride_d != 0 ||
        numerator_h % stride_h != 0 ||
        numerator_w % stride_w != 0) {
        return 0.0f;
    }

    const long long in_d = numerator_d / stride_d;
    const long long in_h = numerator_h / stride_h;
    const long long in_w = numerator_w / stride_w;

    if (in_d < 0 || in_d >= in_depth ||
        in_h < 0 || in_h >= in_height ||
        in_w < 0 || in_w >= in_width ||
        input_channel >= in_channels) {
        return 0.0f;
    }

    const long long offset =
        batch * x_stride_n + input_channel * x_stride_c +
        in_d * x_stride_d + in_h * x_stride_h + in_w * x_stride_w;
    return x[offset];
}

__device__ __forceinline__ float load_implicit_weight(
    const float* __restrict__ weight,
    long long reduction_index,
    long long output_channel,
    long long reduction_size,
    long long in_channels,
    long long kernel_depth,
    long long kernel_height,
    long long kernel_width,
    long long weight_stride_i,
    long long weight_stride_o,
    long long weight_stride_d,
    long long weight_stride_h,
    long long weight_stride_w) {
    if (reduction_index >= reduction_size) {
        return 0.0f;
    }

    const long long kernel_volume =
        kernel_depth * kernel_height * kernel_width;
    const long long input_channel = reduction_index / kernel_volume;
    const long long kernel_index = reduction_index % kernel_volume;

    const long long kw = kernel_index % kernel_width;
    const long long kh = (kernel_index / kernel_width) % kernel_height;
    const long long kd = kernel_index / (kernel_width * kernel_height);

    if (input_channel >= in_channels) {
        return 0.0f;
    }

    const long long offset =
        input_channel * weight_stride_i +
        output_channel * weight_stride_o +
        kd * weight_stride_d +
        kh * weight_stride_h +
        kw * weight_stride_w;
    return weight[offset];
}

// Each warp computes one 16x16 output tile. The 8-wide reduction tiles are
// gathered directly from the input and weights into shared memory.
__global__ void implicit_deconv_tf32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    long long total_rows,
    long long out_spatial,
    long long in_channels,
    long long out_channels,
    long long in_depth,
    long long in_height,
    long long in_width,
    long long out_depth,
    long long out_height,
    long long out_width,
    long long kernel_depth,
    long long kernel_height,
    long long kernel_width,
    long long stride_d,
    long long stride_h,
    long long stride_w,
    long long pad_d,
    long long pad_h,
    long long pad_w,
    long long dilation_d,
    long long dilation_h,
    long long dilation_w,
    long long x_stride_n,
    long long x_stride_c,
    long long x_stride_d,
    long long x_stride_h,
    long long x_stride_w,
    long long weight_stride_i,
    long long weight_stride_o,
    long long weight_stride_d,
    long long weight_stride_h,
    long long weight_stride_w) {
    __shared__ __align__(32) float a_shared[4][16][8];
    __shared__ __align__(32) float b_shared[4][8][16];
    __shared__ __align__(32) float c_shared[4][16][16];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const long long row_start =
        (long long)blockIdx.x * 32 + warp_m * 16;
    const long long col_start =
        (long long)blockIdx.y * 32 + warp_n * 16;

    const long long kernel_volume =
        kernel_depth * kernel_height * kernel_width;
    const long long reduction_size = in_channels * kernel_volume;

    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    for (long long reduction_base = 0;
         reduction_base < reduction_size;
         reduction_base += 8) {
        for (int index = lane; index < 16 * 8; index += 32) {
            const int m = index / 8;
            const int k = index % 8;
            const long long row = row_start + m;
            const long long reduction_index = reduction_base + k;
            float value = 0.0f;
            if (reduction_index < reduction_size) {
                value = load_implicit_input(
                    x, row, reduction_index, total_rows, out_spatial,
                    in_channels, in_depth, in_height, in_width,
                    out_depth, out_height, out_width,
                    kernel_depth, kernel_height, kernel_width,
                    stride_d, stride_h, stride_w,
                    pad_d, pad_h, pad_w,
                    dilation_d, dilation_h, dilation_w,
                    x_stride_n, x_stride_c, x_stride_d, x_stride_h, x_stride_w);
            }
            a_shared[warp][m][k] = value;
        }

        for (int index = lane; index < 8 * 16; index += 32) {
            const int k = index / 16;
            const int n = index % 16;
            const long long reduction_index = reduction_base + k;
            const long long output_channel = col_start + n;
            float value = 0.0f;
            if (reduction_index < reduction_size &&
                output_channel < out_channels) {
                value = load_implicit_weight(
                    weight, reduction_index, output_channel, reduction_size,
                    in_channels, kernel_depth, kernel_height, kernel_width,
                    weight_stride_i, weight_stride_o,
                    weight_stride_d, weight_stride_h, weight_stride_w);
            }
            b_shared[warp][k][n] = value;
        }

        __syncwarp();

        wmma::load_matrix_sync(a_frag, &a_shared[warp][0][0], 8);
        wmma::load_matrix_sync(b_frag, &b_shared[warp][0][0], 16);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        __syncwarp();
    }

    wmma::store_matrix_sync(
        &c_shared[warp][0][0], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    for (int index = lane; index < 16 * 16; index += 32) {
        const int m = index / 16;
        const int n = index % 16;
        const long long row = row_start + m;
        const long long col = col_start + n;
        if (row < total_rows && col < out_channels) {
            out[row * out_channels + col] = c_shared[warp][m][n];
        }
    }
}

torch::Tensor implicit_deconv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t sd, int64_t sh, int64_t sw,
    int64_t pd, int64_t ph, int64_t pw,
    int64_t dd, int64_t dh, int64_t dw,
    int64_t opd, int64_t oph, int64_t opw) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.dim() == 5 && weight.dim() == 5,
                "input and weight must be 5D tensors");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const long long batch = x.size(0);
    const long long in_channels = x.size(1);
    const long long in_depth = x.size(2);
    const long long in_height = x.size(3);
    const long long in_width = x.size(4);

    const long long out_channels = weight.size(1);
    const long long kernel_depth = weight.size(2);
    const long long kernel_height = weight.size(3);
    const long long kernel_width = weight.size(4);

    TORCH_CHECK(weight.size(0) == in_channels,
                "weight input channels must match input channels");

    const long long out_depth =
        (in_depth - 1) * sd - 2 * pd + dd * (kernel_depth - 1) + opd + 1;
    const long long out_height =
        (in_height - 1) * sh - 2 * ph + dh * (kernel_height - 1) + oph + 1;
    const long long out_width =
        (in_width - 1) * sw - 2 * pw + dw * (kernel_width - 1) + opw + 1;

    TORCH_CHECK(out_depth >= 0 && out_height >= 0 && out_width >= 0,
                "invalid transposed convolution output size");

    auto out = torch::empty(
        {batch, out_channels, out_depth, out_height, out_width},
        x.options().memory_format(at::MemoryFormat::ChannelsLast3d));

    if (batch == 0 || out_channels == 0 ||
        out_depth == 0 || out_height == 0 || out_width == 0) {
        return out;
    }

    const long long out_spatial = out_depth * out_height * out_width;
    const long long total_rows = batch * out_spatial;

    const dim3 block(128);
    const dim3 grid(
        static_cast<unsigned int>((total_rows + 31) / 32),
        static_cast<unsigned int>((out_channels + 31) / 32));

    implicit_deconv_tf32_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            out.data_ptr<float>(),
            total_rows,
            out_spatial,
            in_channels,
            out_channels,
            in_depth,
            in_height,
            in_width,
            out_depth,
            out_height,
            out_width,
            kernel_depth,
            kernel_height,
            kernel_width,
            sd, sh, sw,
            pd, ph, pw,
            dd, dh, dw,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4),
            weight.stride(0), weight.stride(1),
            weight.stride(2), weight.stride(3), weight.stride(4));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_IMPLICIT_DECONV = load_inline(
    name="conv_transpose3d_implicit_tf32",
    cpp_sources=_DECONV_CPP_SOURCE,
    cuda_sources=_DECONV_CUDA_SOURCE,
    functions=["implicit_deconv"],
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

        conv = _IMPLICIT_DECONV.implicit_deconv(
            x,
            self.conv_transpose.weight,
            *self.conv_transpose.stride,
            *self.conv_transpose.padding,
            *self.conv_transpose.dilation,
            *self.conv_transpose.output_padding,
        )

        conv = conv.contiguous(memory_format=torch.channels_last_3d)

        return _FUSED_EPILOGUE.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
