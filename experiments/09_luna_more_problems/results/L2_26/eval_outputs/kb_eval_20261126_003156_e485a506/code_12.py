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

__device__ __forceinline__ bool is_aligned_16(const float* ptr) {
    return (reinterpret_cast<unsigned long long>(ptr) & 15ULL) == 0ULL;
}

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// The residual is physically [N, C, spatial], while conv and out are
// physically [N, spatial, C]. Threads load residual float4s along spatial,
// transpose them through shared memory, then process conv/out float4s along C.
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

    const long long bx = static_cast<long long>(blockIdx.x);
    const long long n = bx / spatial_tiles;
    const long long s0 = (bx % spatial_tiles) * 32;
    const long long c0 = static_cast<long long>(blockIdx.y) * 32;
    const int tid = threadIdx.x;

    // Load 32 channels x 32 spatial positions from the residual. Each thread
    // handles four adjacent spatial values for one channel.
    const int load_channel_local = tid / 8;
    const int load_spatial_group = tid % 8;
    const long long load_channel = c0 + load_channel_local;
    const long long load_spatial = s0 + load_spatial_group * 4;

    if (n < batch && load_channel < channels) {
        const float* add_ptr =
            add + (n * channels + load_channel) * spatial + load_spatial;

        if (load_spatial + 3 < spatial && is_aligned_16(add_ptr)) {
            const float4 v = *reinterpret_cast<const float4*>(add_ptr);
            add_tile[load_spatial_group * 4 + 0][load_channel_local] = v.x;
            add_tile[load_spatial_group * 4 + 1][load_channel_local] = v.y;
            add_tile[load_spatial_group * 4 + 2][load_channel_local] = v.z;
            add_tile[load_spatial_group * 4 + 3][load_channel_local] = v.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long long s = load_spatial + j;
                if (s < spatial) {
                    add_tile[load_spatial_group * 4 + j][load_channel_local] =
                        add_ptr[j];
                }
            }
        }
    }

    __syncthreads();

    // Remap threads so each thread handles four adjacent output channels.
    const int spatial_local = tid / 8;
    const int channel_group = tid % 8;
    const long long s = s0 + spatial_local;
    const int channel_local = channel_group * 4;
    const long long c = c0 + channel_local;

    if (n < batch && s < spatial && c + 3 < channels) {
        const long long base = (n * spatial + s) * channels + c;
        const float* conv_ptr = conv + base;
        const float* bias_ptr = bias + c;
        float* out_ptr = out + base;

        if (is_aligned_16(conv_ptr) &&
            is_aligned_16(bias_ptr) &&
            is_aligned_16(out_ptr)) {
            const float4 cv = *reinterpret_cast<const float4*>(conv_ptr);
            const float4 bv = *reinterpret_cast<const float4*>(bias_ptr);

            float4 result;
            result.x = activate_value((cv.x + bv.x) +
                                      add_tile[spatial_local][channel_local + 0]);
            result.y = activate_value((cv.y + bv.y) +
                                      add_tile[spatial_local][channel_local + 1]);
            result.z = activate_value((cv.z + bv.z) +
                                      add_tile[spatial_local][channel_local + 2]);
            result.w = activate_value((cv.w + bv.w) +
                                      add_tile[spatial_local][channel_local + 3]);

            *reinterpret_cast<float4*>(out_ptr) = result;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y =
                    (conv_ptr[j] + bias_ptr[j]) +
                    add_tile[spatial_local][channel_local + j];
                out_ptr[j] = activate_value(y);
            }
        }
    } else if (n < batch && s < spatial) {
        // Masked scalar accesses cover partial channel tiles.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long long channel = c + j;
            if (channel < channels) {
                const long long idx = (n * spatial + s) * channels + channel;
                const float y =
                    (conv[idx] + bias[channel]) +
                    add_tile[spatial_local][channel_local + j];
                out[idx] = activate_value(y);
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
        static_cast<unsigned int>(batch * spatial_tiles),
        static_cast<unsigned int>(channel_tiles),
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
    name="conv_transpose3d_vectorized_fused_epilogue",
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
