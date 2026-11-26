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

// Each block loads a [spatial, channel] tile from the channels-last
// convolution result, transposes it through shared memory, then writes
// contiguous NCDHW output while fusing bias, addition, and activation.
__global__ void fused_epilogue_channels_last_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial)
{
    constexpr int TILE = 32;
    __shared__ float tile[TILE][TILE + 1];

    const long long n = blockIdx.z;
    const long long spatial_base = (long long)blockIdx.x * TILE;
    const long long channel_base = (long long)blockIdx.y * TILE;

    const int tid = threadIdx.x;

    // Coalesced reads from channels-last conv: adjacent lanes access
    // adjacent channels at the same spatial position.
    for (int k = tid; k < TILE * TILE; k += blockDim.x) {
        const int s_local = k / TILE;
        const int c_local = k % TILE;
        const long long s = spatial_base + s_local;
        const long long c = channel_base + c_local;

        if (s < spatial && c < channels) {
            const long long conv_idx = n * spatial * channels + s * channels + c;
            tile[s_local][c_local] = conv[conv_idx];
        }
    }

    __syncthreads();

    // Transposed shared-memory access makes output and add_input writes/reads
    // contiguous in NCDHW order.
    for (int k = tid; k < TILE * TILE; k += blockDim.x) {
        const int c_local = k / TILE;
        const int s_local = k % TILE;
        const long long s = spatial_base + s_local;
        const long long c = channel_base + c_local;

        if (s < spatial && c < channels) {
            const long long out_idx = (n * channels + c) * spatial + s;
            const float y = (tile[s_local][c_local] + bias[c]) + add[out_idx];
            out[out_idx] = activate_value(y);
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
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels, "bias size must match output channels");

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    if (out.numel() == 0) {
        return out;
    }

    constexpr int threads = 256;
    const dim3 grid(
        (unsigned int)((spatial + 31) / 32),
        (unsigned int)((channels + 31) / 32),
        (unsigned int)batch);

    fused_epilogue_channels_last_kernel<<<
        grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial);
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
        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_channels_last = x.contiguous(
            memory_format=torch.channels_last_3d
        )
        conv = F.conv_transpose3d(
            x_channels_last,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
