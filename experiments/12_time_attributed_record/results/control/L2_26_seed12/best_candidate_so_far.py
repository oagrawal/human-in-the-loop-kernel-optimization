import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor fused_add_hardswish_mul_cuda(
    torch::Tensor conv_output,
    torch::Tensor conv_bias,
    torch::Tensor add_input,
    int64_t channels,
    int64_t spatial_volume);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ float fused_pointwise_scalar(
    float conv_value, float bias_value, float residual_value) {
    float v = conv_value + bias_value;
    v = v + residual_value;
    const float clamp_value = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
    const float hardswish = v * clamp_value / 6.0f;
    return v * hardswish;
}

__global__ void fused_add_hardswish_mul_channels_last_kernel(
    const float* conv_output,
    const float* conv_bias,
    const float* add_input,
    float* output,
    int64_t channels,
    int64_t spatial_volume) {
    __shared__ float tile[32][33];

    const int tid = threadIdx.x;
    const int64_t batch = static_cast<int64_t>(blockIdx.z);
    const int64_t spatial_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * 32;

    const int residual_channel = tid >> 3;
    const int residual_vector = tid & 7;
    const int residual_spatial = residual_vector * 4;
    const int64_t global_channel = channel_base + residual_channel;
    const int64_t global_spatial = spatial_base + residual_spatial;

    if (global_channel < channels &&
        (spatial_volume & 3) == 0 &&
        global_spatial + 3 < spatial_volume) {
        const int64_t offset =
            batch * channels * spatial_volume +
            global_channel * spatial_volume +
            global_spatial;
        const float4 values =
            *reinterpret_cast<const float4*>(add_input + offset);
        tile[residual_channel][residual_spatial + 0] = values.x;
        tile[residual_channel][residual_spatial + 1] = values.y;
        tile[residual_channel][residual_spatial + 2] = values.z;
        tile[residual_channel][residual_spatial + 3] = values.w;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int local_spatial = residual_spatial + k;
            const int64_t spatial = spatial_base + local_spatial;
            float value = 0.0f;
            if (global_channel < channels && spatial < spatial_volume) {
                const int64_t offset =
                    batch * channels * spatial_volume +
                    global_channel * spatial_volume +
                    spatial;
                value = add_input[offset];
            }
            tile[residual_channel][local_spatial] = value;
        }
    }

    __syncthreads();

    const int local_spatial = tid >> 3;
    const int channel_group = tid & 7;
    const int64_t spatial = spatial_base + local_spatial;
    const int local_channel = channel_group * 4;
    const int64_t channel = channel_base + local_channel;

    if (spatial < spatial_volume && channel < channels) {
        if ((channels & 3) == 0) {
            const int64_t offset =
                (batch * spatial_volume + spatial) * channels + channel;

            const float4 conv_values =
                *reinterpret_cast<const float4*>(conv_output + offset);
            const float4 bias_values =
                *reinterpret_cast<const float4*>(conv_bias + channel);

            float4 result;
            result.x = fused_pointwise_scalar(
                conv_values.x, bias_values.x,
                tile[local_channel + 0][local_spatial]);
            result.y = fused_pointwise_scalar(
                conv_values.y, bias_values.y,
                tile[local_channel + 1][local_spatial]);
            result.z = fused_pointwise_scalar(
                conv_values.z, bias_values.z,
                tile[local_channel + 2][local_spatial]);
            result.w = fused_pointwise_scalar(
                conv_values.w, bias_values.w,
                tile[local_channel + 3][local_spatial]);

            *reinterpret_cast<float4*>(output + offset) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int64_t output_channel = channel + k;
                if (output_channel < channels) {
                    const int64_t offset =
                        (batch * spatial_volume + spatial) * channels +
                        output_channel;
                    output[offset] = fused_pointwise_scalar(
                        conv_output[offset],
                        conv_bias[output_channel],
                        tile[local_channel + k][local_spatial]);
                }
            }
        }
    }
}

torch::Tensor fused_add_hardswish_mul_cuda(
    torch::Tensor conv_output,
    torch::Tensor conv_bias,
    torch::Tensor add_input,
    int64_t channels,
    int64_t spatial_volume) {
    TORCH_CHECK(conv_output.is_cuda() && conv_bias.is_cuda() && add_input.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_output.scalar_type() == at::kFloat &&
                conv_bias.scalar_type() == at::kFloat &&
                add_input.scalar_type() == at::kFloat,
                "inputs must be FP32 tensors");
    TORCH_CHECK(conv_output.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "convolution output must be channels_last_3d contiguous");
    TORCH_CHECK(conv_bias.is_contiguous() && add_input.is_contiguous(),
                "bias and residual input must be contiguous");
    TORCH_CHECK(conv_output.sizes() == add_input.sizes(),
                "convolution output and add input shapes must match");
    TORCH_CHECK(conv_bias.numel() == channels,
                "convolution bias size must match channel count");
    TORCH_CHECK(channels > 0 && spatial_volume > 0,
                "channel count and spatial volume must be positive");

    c10::cuda::CUDAGuard device_guard(conv_output.device());

    auto output = at::empty_like(
        conv_output, at::MemoryFormat::ChannelsLast3d);

    const int64_t batch = conv_output.size(0);
    const dim3 block(256);
    const dim3 grid(
        static_cast<unsigned int>((spatial_volume + 31) / 32),
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>(batch));

    fused_add_hardswish_mul_channels_last_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv_output.data_ptr<float>(),
            conv_bias.data_ptr<float>(),
            add_input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial_volume);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_pointwise = load_inline(
    name="fused_add_hardswish_mul_channels_last_vectorized",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_add_hardswish_mul_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O3", "--use_fast_math"],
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
        self.conv_transpose.to(memory_format=torch.channels_last_3d)

        self.conv_bias = self.conv_transpose.bias
        self.conv_transpose.bias = None

        # Retained to match the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv_output = self.conv_transpose(x_channels_last)

        spatial_volume = (
            conv_output.size(2) * conv_output.size(3) * conv_output.size(4)
        )
        return _fused_pointwise.fused_add_hardswish_mul_cuda(
            conv_output,
            self.conv_bias,
            add_input,
            conv_output.size(1),
            spatial_volume,
        )
