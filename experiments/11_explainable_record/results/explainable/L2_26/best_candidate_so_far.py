import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_FUSED_POSTOP_EXT = None


def _get_fused_postop_extension():
    global _FUSED_POSTOP_EXT
    if _FUSED_POSTOP_EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_add_hswish_cuda(
            torch::Tensor conv_out,
            torch::Tensor add_input,
            torch::Tensor bias);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_add_hswish", &fused_add_hswish_cuda,
                  "Fused residual add and activation for channels-last ConvTranspose3d output");
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <stdint.h>

        constexpr int TILE_SPATIAL = 64;
        constexpr int TILE_CHANNELS = 32;
        constexpr int SHARED_SPATIAL_PITCH = 68;
        constexpr int THREADS = 256;

        __device__ __forceinline__ float post_op(
            float conv_value, float bias_value, float add_value) {
            const float z = (conv_value + bias_value) + add_value;
            float clamp_value = z + 3.0f;
            if (clamp_value < 0.0f) {
                clamp_value = 0.0f;
            } else if (clamp_value > 6.0f) {
                clamp_value = 6.0f;
            }
            const float hardswish = z * clamp_value / 6.0f;
            return z * hardswish;
        }

        __global__ void fused_add_hswish_kernel(
            const float* __restrict__ conv_out,
            const float* __restrict__ add_input,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int64_t batch_size,
            int64_t channels,
            int64_t spatial) {
            __shared__ __align__(16) float
                residual_tile[TILE_CHANNELS][SHARED_SPATIAL_PITCH];

            const int64_t batch = static_cast<int64_t>(blockIdx.z);
            const int64_t spatial_start =
                static_cast<int64_t>(blockIdx.x) * TILE_SPATIAL;
            const int64_t channel_start =
                static_cast<int64_t>(blockIdx.y) * TILE_CHANNELS;

            // Stage aligned, complete float4 groups directly into shared memory.
            // Unaligned and edge groups use scalar global-to-shared loads.
            constexpr int SPATIAL_GROUPS = TILE_SPATIAL / 4;
            #pragma unroll
            for (int q = threadIdx.x;
                 q < TILE_CHANNELS * SPATIAL_GROUPS;
                 q += THREADS) {
                const int local_channel = q / SPATIAL_GROUPS;
                const int local_spatial = (q % SPATIAL_GROUPS) * 4;
                const int64_t channel = channel_start + local_channel;
                const int64_t spatial_idx = spatial_start + local_spatial;

                if (channel < channels && spatial_idx < spatial) {
                    const int64_t residual_idx =
                        (batch * channels + channel) * spatial + spatial_idx;
                    const bool full_group = spatial_idx + 3 < spatial;
                    const bool aligned = (residual_idx & 3LL) == 0;

                    if (full_group && aligned) {
                        const unsigned int shared_addr =
                            static_cast<unsigned int>(
                                __cvta_generic_to_shared(
                                    &residual_tile[local_channel][local_spatial]));
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 16;\n"
                            :
                            : "r"(shared_addr), "l"(add_input + residual_idx)
                            : "memory");
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (spatial_idx + k < spatial) {
                                residual_tile[local_channel][local_spatial + k] =
                                    add_input[residual_idx + k];
                            }
                        }
                    }
                }
            }

            // Complete each thread's async copies before the shared tile is read.
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            // Keep the existing vectorized output path unchanged.
            constexpr int CHANNEL_GROUPS = TILE_CHANNELS / 4;
            #pragma unroll
            for (int q = threadIdx.x;
                 q < TILE_SPATIAL * CHANNEL_GROUPS;
                 q += THREADS) {
                const int local_spatial = q / CHANNEL_GROUPS;
                const int local_channel = (q % CHANNEL_GROUPS) * 4;
                const int64_t channel = channel_start + local_channel;
                const int64_t spatial_idx = spatial_start + local_spatial;

                if (spatial_idx < spatial && channel < channels) {
                    const int64_t output_base =
                        (batch * spatial + spatial_idx) * channels;
                    const int64_t output_idx = output_base + channel;

                    const bool full_group = channel + 3 < channels;
                    const bool aligned =
                        ((output_idx & 3LL) == 0) && ((channel & 3LL) == 0);

                    if (full_group && aligned) {
                        const float4 cv =
                            *reinterpret_cast<const float4*>(conv_out + output_idx);
                        const float4 bv =
                            *reinterpret_cast<const float4*>(bias + channel);

                        float4 result;
                        result.x = post_op(
                            cv.x, bv.x,
                            residual_tile[local_channel][local_spatial]);
                        result.y = post_op(
                            cv.y, bv.y,
                            residual_tile[local_channel + 1][local_spatial]);
                        result.z = post_op(
                            cv.z, bv.z,
                            residual_tile[local_channel + 2][local_spatial]);
                        result.w = post_op(
                            cv.w, bv.w,
                            residual_tile[local_channel + 3][local_spatial]);

                        *reinterpret_cast<float4*>(output + output_idx) = result;
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int64_t c = channel + k;
                            if (c < channels) {
                                const int64_t idx = output_base + c;
                                output[idx] = post_op(
                                    conv_out[idx],
                                    bias[c],
                                    residual_tile[local_channel + k][local_spatial]);
                            }
                        }
                    }
                }
            }
        }

        torch::Tensor fused_add_hswish_cuda(
            torch::Tensor conv_out,
            torch::Tensor add_input,
            torch::Tensor bias) {
            TORCH_CHECK(conv_out.is_cuda() && add_input.is_cuda() && bias.is_cuda(),
                        "inputs must be CUDA tensors");
            TORCH_CHECK(conv_out.scalar_type() == torch::kFloat32 &&
                        add_input.scalar_type() == torch::kFloat32 &&
                        bias.scalar_type() == torch::kFloat32,
                        "inputs must be float32");
            TORCH_CHECK(conv_out.sizes() == add_input.sizes(),
                        "convolution and residual input shapes must match");
            TORCH_CHECK(conv_out.dim() == 5,
                        "convolution output must be NCDHW");
            TORCH_CHECK(bias.dim() == 1 &&
                        bias.size(0) == conv_out.size(1),
                        "bias must have one value per output channel");
            TORCH_CHECK(conv_out.device() == add_input.device() &&
                        conv_out.device() == bias.device(),
                        "inputs must be on the same device");
            TORCH_CHECK(
                conv_out.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "convolution output must use channels_last_3d storage");

            c10::cuda::CUDAGuard device_guard(conv_out.device());

            add_input = add_input.contiguous();
            bias = bias.contiguous();

            auto output = torch::empty_like(conv_out);
            const int64_t batch_size = conv_out.size(0);
            const int64_t channels = conv_out.size(1);
            const int64_t spatial =
                conv_out.size(2) * conv_out.size(3) * conv_out.size(4);

            if (conv_out.numel() == 0) {
                return output;
            }

            const dim3 grid(
                static_cast<unsigned int>(
                    (spatial + TILE_SPATIAL - 1) / TILE_SPATIAL),
                static_cast<unsigned int>(
                    (channels + TILE_CHANNELS - 1) / TILE_CHANNELS),
                static_cast<unsigned int>(batch_size));

            cudaStream_t stream =
                at::cuda::getCurrentCUDAStream(conv_out.get_device()).stream();
            fused_add_hswish_kernel<<<grid, THREADS, 0, stream>>>(
                conv_out.data_ptr<float>(),
                add_input.data_ptr<float>(),
                bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch_size,
                channels,
                spatial);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        """

        _FUSED_POSTOP_EXT = load_inline(
            name="channels_last_cp_async_fused_add_hswish_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _FUSED_POSTOP_EXT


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
        # Retained to match the original module; this parameter is unused.
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._fused_postop = _get_fused_postop_extension()

    def forward(self, x, add_input):
        conv = self.conv_transpose
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv_raw = F.conv_transpose3d(
            x_channels_last,
            conv.weight,
            bias=None,
            stride=conv.stride,
            padding=conv.padding,
            output_padding=conv.output_padding,
            groups=conv.groups,
            dilation=conv.dilation,
        )
        return self._fused_postop.fused_add_hswish(
            conv_raw, add_input, conv.bias
        )
