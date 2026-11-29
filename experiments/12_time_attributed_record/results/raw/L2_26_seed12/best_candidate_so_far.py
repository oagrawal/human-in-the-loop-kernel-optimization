import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_EXT = None


def _get_extension():
    global _EXT
    if _EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>
        #include <c10/cuda/CUDAGuard.h>

        void fused_add_hardswish_cuda(
            torch::Tensor conv,
            torch::Tensor add_input,
            torch::Tensor bias
        );

        torch::Tensor fused_add_hardswish(
            torch::Tensor conv,
            torch::Tensor add_input,
            torch::Tensor bias
        ) {
            TORCH_CHECK(conv.is_cuda() && add_input.is_cuda() && bias.is_cuda(),
                        "inputs must be CUDA tensors");
            TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                        add_input.scalar_type() == at::kFloat &&
                        bias.scalar_type() == at::kFloat,
                        "inputs must be float32");
            TORCH_CHECK(conv.dim() == 5, "conv must be a 5D NCDHW tensor");
            TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                        "conv must be channels_last_3d contiguous");
            TORCH_CHECK(add_input.is_contiguous() && bias.is_contiguous(),
                        "add_input and bias must be contiguous");
            TORCH_CHECK(conv.sizes() == add_input.sizes(),
                        "input shapes must match");

            const int64_t channels = conv.size(1);
            TORCH_CHECK(bias.numel() == channels,
                        "bias size must match output channels");

            // conv is a temporary; use its storage for the epilogue result.
            c10::cuda::CUDAGuard device_guard(conv.device());
            fused_add_hardswish_cuda(conv, add_input, bias);
            return conv;
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <stdint.h>

        __device__ __forceinline__ float fused_value(
            float conv_value,
            float add_value,
            float bias_value
        ) {
            const float z = (conv_value + bias_value) + add_value;
            if (z <= -3.0f) {
                return 0.0f;
            } else if (z >= 3.0f) {
                return z * z;
            } else {
                return (z * z) * (z + 3.0f) * (1.0f / 6.0f);
            }
        }

        __device__ __forceinline__ bool aligned16(const float* ptr) {
            return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
        }

        __global__ void fused_add_hardswish_kernel(
            // Each output element is read before its unique thread writes it.
            float* conv,
            const float* __restrict__ add_input,
            const float* __restrict__ bias,
            int64_t channels,
            int64_t spatial_size
        ) {
            __shared__ float add_tile[32][33];

            const int64_t channel_base =
                static_cast<int64_t>(blockIdx.x) * 32;
            const int64_t spatial_base =
                static_cast<int64_t>(blockIdx.y) * 32;
            const int64_t batch = static_cast<int64_t>(blockIdx.z);

            const int load_channel_local =
                static_cast<int>(threadIdx.y) * 4 +
                static_cast<int>(threadIdx.x) / 8;
            const int64_t load_channel = channel_base + load_channel_local;
            const int64_t load_spatial =
                spatial_base + (static_cast<int>(threadIdx.x) % 8) * 4;

            float4 residual;
            residual.x = residual.y = residual.z = residual.w = 0.0f;

            if (load_channel < channels) {
                const int64_t residual_offset =
                    (batch * channels + load_channel) * spatial_size +
                    load_spatial;

                if (load_spatial + 3 < spatial_size &&
                    aligned16(add_input + residual_offset)) {
                    residual = *reinterpret_cast<const float4*>(
                        add_input + residual_offset
                    );
                } else {
                    if (load_spatial < spatial_size)
                        residual.x = add_input[residual_offset];
                    if (load_spatial + 1 < spatial_size)
                        residual.y = add_input[residual_offset + 1];
                    if (load_spatial + 2 < spatial_size)
                        residual.z = add_input[residual_offset + 2];
                    if (load_spatial + 3 < spatial_size)
                        residual.w = add_input[residual_offset + 3];
                }
            }

            const int spatial_local =
                (static_cast<int>(threadIdx.x) % 8) * 4;
            add_tile[load_channel_local][spatial_local + 0] = residual.x;
            add_tile[load_channel_local][spatial_local + 1] = residual.y;
            add_tile[load_channel_local][spatial_local + 2] = residual.z;
            add_tile[load_channel_local][spatial_local + 3] = residual.w;

            __syncthreads();

            const int channel_group =
                static_cast<int>(threadIdx.x) % 8;
            const int channel_local = channel_group * 4;
            const int spatial_consume_local =
                static_cast<int>(threadIdx.y) * 4 +
                static_cast<int>(threadIdx.x) / 8;

            const int64_t channel = channel_base + channel_local;
            const int64_t spatial = spatial_base + spatial_consume_local;

            if (spatial < spatial_size && channel < channels) {
                const int64_t row = batch * spatial_size + spatial;
                const int64_t offset = row * channels + channel;

                float4 bias_values;
                bias_values.x = bias_values.y =
                    bias_values.z = bias_values.w = 0.0f;

                if (channel + 3 < channels &&
                    aligned16(bias + channel)) {
                    bias_values = *reinterpret_cast<const float4*>(
                        bias + channel
                    );
                } else {
                    if (channel < channels)
                        bias_values.x = bias[channel + 0];
                    if (channel + 1 < channels)
                        bias_values.y = bias[channel + 1];
                    if (channel + 2 < channels)
                        bias_values.z = bias[channel + 2];
                    if (channel + 3 < channels)
                        bias_values.w = bias[channel + 3];
                }

                if (channel + 3 < channels &&
                    aligned16(conv + offset)) {
                    const float4 conv_values =
                        *reinterpret_cast<const float4*>(conv + offset);

                    const int shared_spatial = spatial_consume_local;
                    const float4 residual_values = make_float4(
                        add_tile[channel_local + 0][shared_spatial],
                        add_tile[channel_local + 1][shared_spatial],
                        add_tile[channel_local + 2][shared_spatial],
                        add_tile[channel_local + 3][shared_spatial]
                    );

                    const float4 result = make_float4(
                        fused_value(conv_values.x, residual_values.x, bias_values.x),
                        fused_value(conv_values.y, residual_values.y, bias_values.y),
                        fused_value(conv_values.z, residual_values.z, bias_values.z),
                        fused_value(conv_values.w, residual_values.w, bias_values.w)
                    );

                    *reinterpret_cast<float4*>(conv + offset) = result;
                } else {
                    const float residual0 =
                        add_tile[channel_local + 0][spatial_consume_local];
                    const float residual1 =
                        add_tile[channel_local + 1][spatial_consume_local];
                    const float residual2 =
                        add_tile[channel_local + 2][spatial_consume_local];
                    const float residual3 =
                        add_tile[channel_local + 3][spatial_consume_local];

                    if (channel < channels) {
                        conv[offset + 0] = fused_value(
                            conv[offset + 0], residual0, bias_values.x
                        );
                    }
                    if (channel + 1 < channels) {
                        conv[offset + 1] = fused_value(
                            conv[offset + 1], residual1, bias_values.y
                        );
                    }
                    if (channel + 2 < channels) {
                        conv[offset + 2] = fused_value(
                            conv[offset + 2], residual2, bias_values.z
                        );
                    }
                    if (channel + 3 < channels) {
                        conv[offset + 3] = fused_value(
                            conv[offset + 3], residual3, bias_values.w
                        );
                    }
                }
            }
        }

        void fused_add_hardswish_cuda(
            torch::Tensor conv,
            torch::Tensor add_input,
            torch::Tensor bias
        ) {
            const int64_t n = conv.size(0);
            const int64_t channels = conv.size(1);
            const int64_t spatial_size =
                conv.size(2) * conv.size(3) * conv.size(4);

            if (n == 0 || channels == 0 || spatial_size == 0) {
                return;
            }

            const dim3 threads(32, 8);
            const dim3 grid(
                static_cast<unsigned int>((channels + 31) / 32),
                static_cast<unsigned int>((spatial_size + 31) / 32),
                static_cast<unsigned int>(n)
            );

            fused_add_hardswish_kernel<<<
                grid, threads, 0, at::cuda::getCurrentCUDAStream()
            >>>(
                conv.data_ptr<float>(),
                add_input.data_ptr<float>(),
                bias.data_ptr<float>(),
                channels,
                spatial_size
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        """

        _EXT = load_inline(
            name="fused_add_hardswish_inplace_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["fused_add_hardswish"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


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
        torch.backends.cudnn.benchmark = True

        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._fused_ops = _get_extension()

    def forward(self, x, add_input):
        torch.backends.cudnn.benchmark = True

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
        return self._fused_ops.fused_add_hardswish(
            conv, add_input, self.conv_transpose.bias
        )
