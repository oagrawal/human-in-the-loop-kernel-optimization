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

__device__ __forceinline__ float apply_epilogue(
    float conv_value,
    float add_value,
    float bias_value)
{
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Each block transposes a 32-spatial-position by 32-channel tile.
// Loads from the channels-last convolution result are coalesced, while
// stores to the contiguous NCHW output are coalesced along the spatial axis.
__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_size)
{
    constexpr int TILE = 32;
    constexpr int THREADS = 256;
    __shared__ float tile[TILE][TILE + 1];

    const long long batch = blockIdx.z;
    const long long spatial_start = (long long)blockIdx.x * TILE;
    const long long channel_start = (long long)blockIdx.y * TILE;
    const int tid = threadIdx.x;

    // Stage the channels-last convolution tile in shared memory.
    for (int q = tid; q < TILE * TILE; q += THREADS) {
        const int s_local = q / TILE;
        const int c_local = q % TILE;
        const long long s = spatial_start + s_local;
        const long long c = channel_start + c_local;

        if (s < spatial_size && c < channels) {
            const long long conv_idx =
                (batch * spatial_size + s) * channels + c;
            tile[s_local][c_local] = conv[conv_idx];
        } else {
            tile[s_local][c_local] = 0.0f;
        }
    }
    __syncthreads();

    // Read the transposed tile and write contiguous NCHW output.
    for (int q = tid; q < TILE * TILE; q += THREADS) {
        const int c_local = q / TILE;
        const int s_local = q % TILE;
        const long long s = spatial_start + s_local;
        const long long c = channel_start + c_local;

        if (s < spatial_size && c < channels) {
            const long long nchw_idx =
                (batch * channels + c) * spatial_size + s;
            const float value = tile[s_local][c_local];
            const float result = apply_epilogue(
                value, add[nchw_idx], bias[c]);
            out[nchw_idx] = result;
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias)
{
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv output must be 5D");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv output must be channels-last 3D");
    TORCH_CHECK(bias.numel() == conv.size(1),
                "bias size must match output channels");
    TORCH_CHECK(conv.device() == add.device() &&
                conv.device() == bias.device(),
                "inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_size = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial_size =
        conv.size(2) * conv.size(3) * conv.size(4);

    auto out = torch::empty_like(add, torch::MemoryFormat::Contiguous);
    if (out.numel() == 0) {
        return out;
    }

    const dim3 grid(
        (unsigned int)((spatial_size + 31) / 32),
        (unsigned int)((channels + 31) / 32),
        (unsigned int)batch_size);

    fused_transpose_epilogue_kernel<<<
        grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_fused_epilogue",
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

        # Keep the convolution weights in the channels-last 3D format.
        self.conv_transpose.weight.data = self.conv_transpose.weight.data.contiguous(
            memory_format=torch.channels_last_3d
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_channels_last,
            self.conv_transpose.weight,
            None,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups,
            self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
