import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_add_hardswish_nhwc(
    torch::Tensor conv_out,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

constexpr int TILE = 32;
constexpr int VEC = 4;
constexpr int VECTORS_PER_ROW = TILE / VEC;
constexpr int SHARED_PITCH = TILE + 4;

// Branchless form of the original piecewise expression.
__device__ __forceinline__ float fused_value(float conv, float bias, float add) {
    const float z = (conv + bias) + add;
    const float t = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
    return z * ((z * t) / 6.0f);
}

__device__ __forceinline__ void cp_async_16(float* dst, const float* src) {
    const unsigned int shared_addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :
        : "r"(shared_addr), "l"(src)
        : "memory");
}

__global__ void fused_nhwc_kernel(
    float* __restrict__ conv_out,
    const float* __restrict__ add_input,
    const float* __restrict__ conv_bias,
    int64_t batch,
    int64_t channels,
    int64_t spatial_size,
    bool vectorize_add,
    bool vectorize_output) {

    __shared__ float add_tile[TILE][SHARED_PITCH];

    const int64_t b = static_cast<int64_t>(blockIdx.z);
    const int64_t spatial_base = static_cast<int64_t>(blockIdx.x) * TILE;
    const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * TILE;

    if (vectorize_add) {
        for (int idx = threadIdx.x; idx < TILE * VECTORS_PER_ROW;
             idx += blockDim.x) {
            const int local_c = idx / VECTORS_PER_ROW;
            const int local_s = (idx % VECTORS_PER_ROW) * VEC;
            const int64_t c = channel_base + local_c;
            const int64_t s = spatial_base + local_s;

            if (b < batch && c < channels && s + 3 < spatial_size) {
                const int64_t offset = (b * channels + c) * spatial_size + s;
                cp_async_16(&add_tile[local_c][local_s], add_input + offset);
            } else {
                for (int k = 0; k < VEC; ++k) {
                    float value = 0.0f;
                    if (b < batch && c < channels && s + k < spatial_size) {
                        const int64_t offset =
                            (b * channels + c) * spatial_size + s + k;
                        value = add_input[offset];
                    }
                    add_tile[local_c][local_s + k] = value;
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    } else {
        for (int idx = threadIdx.x; idx < TILE * TILE; idx += blockDim.x) {
            const int local_c = idx / TILE;
            const int local_s = idx % TILE;
            const int64_t c = channel_base + local_c;
            const int64_t s = spatial_base + local_s;

            if (b < batch && c < channels && s < spatial_size) {
                add_tile[local_c][local_s] =
                    add_input[(b * channels + c) * spatial_size + s];
            } else {
                add_tile[local_c][local_s] = 0.0f;
            }
        }
    }

    float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f, cv3 = 0.0f;
    float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;
    bool output_valid = false;
    int output_local_s = 0;
    int output_local_c = 0;
    int64_t output_offset = 0;

    if (vectorize_output) {
        const int idx = threadIdx.x;
        output_local_s = idx / VECTORS_PER_ROW;
        output_local_c = (idx % VECTORS_PER_ROW) * VEC;
        const int64_t c = channel_base + output_local_c;
        const int64_t s = spatial_base + output_local_s;

        if (b < batch && s < spatial_size && c + 3 < channels) {
            output_offset = (b * spatial_size + s) * channels + c;
            const float4 cv =
                *reinterpret_cast<const float4*>(conv_out + output_offset);
            const float4 bias =
                *reinterpret_cast<const float4*>(conv_bias + c);
            cv0 = cv.x;
            cv1 = cv.y;
            cv2 = cv.z;
            cv3 = cv.w;
            bias0 = bias.x;
            bias1 = bias.y;
            bias2 = bias.z;
            bias3 = bias.w;
            output_valid = true;
        }
    } else {
        const int idx = threadIdx.x;
        output_local_s = idx / TILE;
        output_local_c = idx % TILE;
        const int64_t c = channel_base + output_local_c;
        const int64_t s = spatial_base + output_local_s;

        if (b < batch && c < channels && s < spatial_size) {
            output_offset = (b * spatial_size + s) * channels + c;
            cv0 = conv_out[output_offset];
            bias0 = conv_bias[c];
            output_valid = true;
        }
    }

    if (vectorize_add) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    if (vectorize_output) {
        if (output_valid) {
            float4 result;
            result.x = fused_value(
                cv0, bias0, add_tile[output_local_c + 0][output_local_s]);
            result.y = fused_value(
                cv1, bias1, add_tile[output_local_c + 1][output_local_s]);
            result.z = fused_value(
                cv2, bias2, add_tile[output_local_c + 2][output_local_s]);
            result.w = fused_value(
                cv3, bias3, add_tile[output_local_c + 3][output_local_s]);
            *reinterpret_cast<float4*>(conv_out + output_offset) = result;
        }
    } else if (output_valid) {
        conv_out[output_offset] = fused_value(
            cv0, bias0, add_tile[output_local_c][output_local_s]);
    }
}

torch::Tensor fused_add_hardswish_nhwc(
    torch::Tensor conv_out,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size) {

    TORCH_CHECK(conv_out.is_cuda() && add_input.is_cuda() && conv_bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat &&
                add_input.scalar_type() == at::kFloat &&
                conv_bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(add_input.is_contiguous() && conv_bias.is_contiguous(),
                "add_input and bias must be contiguous");
    TORCH_CHECK(conv_out.dim() == 5 && add_input.sizes() == conv_out.sizes(),
                "input shapes must match and be 5D");
    TORCH_CHECK(channels == conv_out.size(1) &&
                conv_bias.numel() == channels &&
                channels > 0 && spatial_size > 0,
                "invalid bias or output dimensions");
    TORCH_CHECK(conv_out.device() == add_input.device() &&
                conv_out.device() == conv_bias.device(),
                "inputs must be on the same device");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int64_t batch = conv_out.size(0);
    const bool add_aligned =
        (reinterpret_cast<uintptr_t>(add_input.data_ptr<float>()) & 15u) == 0;
    const bool output_aligned =
        (reinterpret_cast<uintptr_t>(conv_out.data_ptr<float>()) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(conv_bias.data_ptr<float>()) & 15u) == 0;

    const bool vectorize_add = add_aligned && (spatial_size % 4 == 0);
    const bool vectorize_output = output_aligned && (channels % 4 == 0);

    const dim3 grid(
        static_cast<unsigned int>((spatial_size + TILE - 1) / TILE),
        static_cast<unsigned int>((channels + TILE - 1) / TILE),
        static_cast<unsigned int>(batch));

    fused_nhwc_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        batch,
        channels,
        spatial_size,
        vectorize_add,
        vectorize_output);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return conv_out;
}
"""

_fused_ext = load_inline(
    name="fused_add_hardswish_nhwc_branchless_ext",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["fused_add_hardswish_nhwc"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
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

        torch.backends.cudnn.benchmark = True

        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.conv_transpose.weight.data = (
            self.conv_transpose.weight.data.contiguous(
                memory_format=torch.channels_last_3d
            )
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv_out = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        conv_out = conv_out.contiguous(memory_format=torch.channels_last_3d)

        spatial_size = conv_out.size(2) * conv_out.size(3) * conv_out.size(4)
        return _fused_ext.fused_add_hardswish_nhwc(
            conv_out,
            add_input,
            self.conv_transpose.bias,
            conv_out.size(1),
            spatial_size,
        )
