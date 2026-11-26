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

__device__ __forceinline__ long long source_offset(
    long long n, long long c, long long s,
    long long depth, long long height, long long width,
    long long stride_n, long long stride_c, long long stride_d,
    long long stride_h, long long stride_w) {
    const long long hw = height * width;
    const long long d = s / hw;
    const long long rem = s - d * hw;
    const long long h = rem / width;
    const long long w = rem - h * width;
    return n * stride_n + c * stride_c +
           d * stride_d + h * stride_h + w * stride_w;
}

// Fast path for contiguous NCDHW convolution output; add and output are
// contiguous NCDHW as well.
__global__ void flat_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long total,
    long long channels,
    long long spatial,
    bool direct,
    long long depth, long long height, long long width,
    long long stride_n, long long stride_c, long long stride_d,
    long long stride_h, long long stride_w) {
    const long long i =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    const long long c = (i / spatial) % channels;
    float conv_value;
    if (direct) {
        conv_value = conv[i];
    } else {
        const long long n = i / (channels * spatial);
        const long long s = i % spatial;
        const long long src = source_offset(
            n, c, s, depth, height, width,
            stride_n, stride_c, stride_d, stride_h, stride_w);
        conv_value = conv[src];
    }
    out[i] = epilogue_value(conv_value, bias[c], add[i]);
}

// For channels-last convolution output, transpose through shared memory while
// applying the epilogue and writing contiguous NCDHW output.
__global__ void tiled_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial,
    long long depth, long long height, long long width,
    long long stride_n, long long stride_c, long long stride_d,
    long long stride_h, long long stride_w,
    bool packed_channels_last) {
    __shared__ float tile[32][33];

    const long long n = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const long long spatial_in = (long long)blockIdx.y * 32 + ty;
    const long long channel_in = (long long)blockIdx.x * 32 + tx * 4;

    if (spatial_in < spatial && channel_in < channels) {
        if (packed_channels_last && (channels & 3LL) == 0 &&
            channel_in + 3 < channels) {
            const long long input_idx =
                (n * spatial + spatial_in) * channels + channel_in;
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
                    const long long src = source_offset(
                        n, c, spatial_in, depth, height, width,
                        stride_n, stride_c, stride_d, stride_h, stride_w);
                    tile[ty][c - (long long)blockIdx.x * 32] = conv[src];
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
            const long long idx =
                n * channels * spatial + channel_out * spatial + spatial_out;

            const float4 a = *reinterpret_cast<const float4*>(add + idx);
            const float4 v = make_float4(
                tile[tx * 4 + 0][ty],
                tile[tx * 4 + 1][ty],
                tile[tx * 4 + 2][ty],
                tile[tx * 4 + 3][ty]);

            const float4 result = make_float4(
                epilogue_value(v.x, b, a.x),
                epilogue_value(v.y, b, a.y),
                epilogue_value(v.z, b, a.z),
                epilogue_value(v.w, b, a.w));

            *reinterpret_cast<float4*>(out + idx) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long s = spatial_out + k;
                if (s < spatial) {
                    const long long idx =
                        n * channels * spatial + channel_out * spatial + s;
                    const float v = tile[tx * 4 + k][ty];
                    out[idx] = epilogue_value(v, b, add[idx]);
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
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long depth = conv.size(2);
    const long long height = conv.size(3);
    const long long width = conv.size(4);
    const long long spatial = depth * height * width;
    const long long total = batch * channels * spatial;

    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty_like(add, at::MemoryFormat::Contiguous);
    if (batch == 0 || channels == 0 || spatial == 0) {
        return out;
    }

    const long long stride_n = conv.stride(0);
    const long long stride_c = conv.stride(1);
    const long long stride_d = conv.stride(2);
    const long long stride_h = conv.stride(3);
    const long long stride_w = conv.stride(4);

    if (conv.is_contiguous()) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        flat_epilogue_kernel<<<blocks, threads, 0,
            at::cuda::getCurrentCUDAStream()>>>(
                conv.data_ptr<float>(), add.data_ptr<float>(),
                bias.data_ptr<float>(), out.data_ptr<float>(),
                total, channels, spatial, true,
                depth, height, width,
                stride_n, stride_c, stride_d, stride_h, stride_w);
    } else if (stride_c == 1) {
        const bool packed_channels_last =
            stride_w == channels &&
            stride_h == width * channels &&
            stride_d == height * width * channels &&
            stride_n == spatial * channels;

        const dim3 block(8, 32);
        const dim3 grid(
            static_cast<unsigned int>((channels + 31) / 32),
            static_cast<unsigned int>((spatial + 31) / 32),
            static_cast<unsigned int>(batch));

        tiled_epilogue_kernel<<<grid, block, 0,
            at::cuda::getCurrentCUDAStream()>>>(
                conv.data_ptr<float>(), add.data_ptr<float>(),
                bias.data_ptr<float>(), out.data_ptr<float>(),
                channels, spatial, depth, height, width,
                stride_n, stride_c, stride_d, stride_h, stride_w,
                packed_channels_last);
    } else {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        flat_epilogue_kernel<<<blocks, threads, 0,
            at::cuda::getCurrentCUDAStream()>>>(
                conv.data_ptr<float>(), add.data_ptr<float>(),
                bias.data_ptr<float>(), out.data_ptr<float>(),
                total, channels, spatial, false,
                depth, height, width,
                stride_n, stride_c, stride_d, stride_h, stride_w);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_native_layout_epilogue",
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

        add_input = add_input.contiguous()
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
