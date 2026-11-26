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

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__device__ __forceinline__ bool is_aligned_16(const float* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}

// The residual is contiguous [N,C,spatial], while conv and output are
// channels-last [N,spatial,C]. Each block handles a 32x32 tile.
__global__ void fused_epilogue_tiled(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long batch,
    long long channels,
    long long spatial,
    long long spatial_tiles)
{
    __shared__ float add_tile[32][33];

    const long long bx = (long long)blockIdx.x;
    const long long n = bx / spatial_tiles;
    const long long s0 = (bx % spatial_tiles) * 32;
    const long long c0 = (long long)blockIdx.y * 32;
    const int tid = threadIdx.x;

    // Residual load mapping: each thread loads four consecutive spatial
    // values for one channel, using float4 when the address is aligned.
    const int add_channel_local = tid / 8;
    const int add_spatial_local = (tid % 8) * 4;
    const long long add_channel = c0 + add_channel_local;
    const long long add_spatial = s0 + add_spatial_local;

    if (n < batch && add_channel < channels) {
        const long long add_idx =
            (n * channels + add_channel) * spatial + add_spatial;
        const float* add_ptr = add + add_idx;

        if (add_spatial + 3 < spatial && is_aligned_16(add_ptr)) {
            const float4 v = *reinterpret_cast<const float4*>(add_ptr);
            add_tile[add_spatial_local + 0][add_channel_local] = v.x;
            add_tile[add_spatial_local + 1][add_channel_local] = v.y;
            add_tile[add_spatial_local + 2][add_channel_local] = v.z;
            add_tile[add_spatial_local + 3][add_channel_local] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (add_spatial + k < spatial) {
                    add_tile[add_spatial_local + k][add_channel_local] =
                        add[add_idx + k];
                }
            }
        }
    }

    __syncthreads();

    // Compute mapping: each thread handles one spatial position and four
    // adjacent channels. Incomplete or unaligned vectors use scalar accesses.
    const int spatial_local = tid / 8;
    const int channel_vector_local = (tid % 8) * 4;
    const long long s = s0 + spatial_local;
    const long long c = c0 + channel_vector_local;

    if (n < batch && s < spatial) {
        const long long conv_idx = (n * spatial + s) * channels + c;
        const float* conv_ptr = conv + conv_idx;
        float* out_ptr = out + conv_idx;

        if (c + 3 < channels &&
            is_aligned_16(conv_ptr) &&
            is_aligned_16(out_ptr) &&
            is_aligned_16(bias + c)) {
            const float4 cv = *reinterpret_cast<const float4*>(conv_ptr);
            const float4 bv = *reinterpret_cast<const float4*>(bias + c);

            float4 result;
            result.x = activate_value(
                (cv.x + bv.x) + add_tile[spatial_local][channel_vector_local + 0]);
            result.y = activate_value(
                (cv.y + bv.y) + add_tile[spatial_local][channel_vector_local + 1]);
            result.z = activate_value(
                (cv.z + bv.z) + add_tile[spatial_local][channel_vector_local + 2]);
            result.w = activate_value(
                (cv.w + bv.w) + add_tile[spatial_local][channel_vector_local + 3]);

            *reinterpret_cast<float4*>(out_ptr) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (c + k < channels) {
                    const float y =
                        (conv[conv_idx + k] + bias[c + k]) +
                        add_tile[spatial_local][channel_vector_local + k];
                    out[conv_idx + k] = activate_value(y);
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
                "inputs must be 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match output channels");

    auto out = torch::empty_like(conv);
    if (conv.numel() == 0) {
        return out;
    }

    const long long spatial_tiles = (spatial + 31) / 32;
    const long long channel_tiles = (channels + 31) / 32;
    const dim3 grid(
        (unsigned int)(batch * spatial_tiles),
        (unsigned int)channel_tiles,
        1);

    fused_epilogue_tiled<<<grid, 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            batch,
            channels,
            spatial,
            spatial_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_layout_fused_epilogue_vec4",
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

        self.conv_transpose.weight.data = (
            self.conv_transpose.weight.detach().contiguous(
                memory_format=torch.channels_last_3d
            )
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_cl,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
