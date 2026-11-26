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
    const float y = (conv_value + bias_value) + add_value;
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Each block handles a 32-spatial-position by 32-channel tile.
// The shared-memory transpose lets add be loaded coalesced from NCDHW,
// while conv and output are accessed coalesced in channels-last layout.
__global__ void fused_epilogue_channels_last_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_size)
{
    __shared__ float add_tile[32][33];

    const long long batch = blockIdx.z;
    const long long spatial_start = (long long)blockIdx.x * 32;
    const long long channel_start = (long long)blockIdx.y * 32;

    // Load add in NCDHW order, with adjacent lanes reading adjacent spatial
    // positions for a channel.
    for (int k = threadIdx.x; k < 1024; k += blockDim.x) {
        const int local_channel = k / 32;
        const int local_spatial = k % 32;
        const long long channel = channel_start + local_channel;
        const long long spatial = spatial_start + local_spatial;

        if (channel < channels && spatial < spatial_size) {
            const long long add_offset =
                batch * channels * spatial_size +
                channel * spatial_size + spatial;
            add_tile[local_channel][local_spatial] = add[add_offset];
        }
    }
    __syncthreads();

    // Consume the tile in NHWC order so conv and output accesses are coalesced.
    for (int k = threadIdx.x; k < 1024; k += blockDim.x) {
        const int local_spatial = k / 32;
        const int local_channel = k % 32;
        const long long channel = channel_start + local_channel;
        const long long spatial = spatial_start + local_spatial;

        if (channel < channels && spatial < spatial_size) {
            const long long offset =
                batch * spatial_size * channels +
                spatial * channels + channel;

            const float add_value = add_tile[local_channel][local_spatial];
            out[offset] = apply_epilogue(
                conv[offset], add_value, bias[channel]);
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
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last");
    TORCH_CHECK(add.is_contiguous(),
                "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(),
                "input shapes must match");
    TORCH_CHECK(conv.dim() == 5,
                "conv output must be 5D");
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

    auto out = torch::empty(
        conv.sizes(),
        conv.options().memory_format(at::MemoryFormat::ChannelsLast3d));

    if (conv.numel() == 0) {
        return out;
    }

    const dim3 grid(
        (unsigned int)((spatial_size + 31) / 32),
        (unsigned int)((channels + 31) / 32),
        (unsigned int)batch_size);

    fused_epilogue_channels_last_kernel<<<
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
    extra_cuda_cflags=["-O3"],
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
        # Store the transposed-convolution weight in channels-last format so
        # it does not need to be converted on each forward pass.
        self.conv_transpose.to(memory_format=torch.channels_last_3d)

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        weight_cl = self.conv_transpose.weight.contiguous(
            memory_format=torch.channels_last_3d
        )

        conv = F.conv_transpose3d(
            x_cl,
            weight_cl,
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
