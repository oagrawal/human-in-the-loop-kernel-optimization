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

constexpr int TILE = 16;

__global__ void fused_epilogue_channels_last_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_volume,
    long long spatial_count)
{
    // Load add_input in NCDHW order, with adjacent lanes traversing spatial
    // positions. The shared-memory tile is then read transposed for the
    // channels-last convolution and output.
    __shared__ float add_tile[TILE][TILE + 1];

    const int tid = threadIdx.x;

    const int load_c_local = tid / TILE;
    const int load_s_local = tid % TILE;
    const long long load_c =
        (long long)blockIdx.y * TILE + load_c_local;
    const long long load_q =
        (long long)blockIdx.x * TILE + load_s_local;

    if (load_c < channels && load_q < spatial_count) {
        const long long n = load_q / spatial_volume;
        const long long s = load_q % spatial_volume;
        const long long add_idx =
            (n * channels + load_c) * spatial_volume + s;
        add_tile[load_c_local][load_s_local] = add[add_idx];
    } else {
        add_tile[load_c_local][load_s_local] = 0.0f;
    }

    __syncthreads();

    // Output threads traverse channels contiguously, matching the
    // channels-last layout of conv and out.
    const int out_s_local = tid / TILE;
    const int out_c_local = tid % TILE;
    const long long c = (long long)blockIdx.y * TILE + out_c_local;
    const long long q = (long long)blockIdx.x * TILE + out_s_local;

    if (c < channels && q < spatial_count) {
        const long long out_idx = q * channels + c;
        float y = conv[out_idx] + bias[c];
        y = y + add_tile[out_c_local][out_s_local];

        const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        out[out_idx] = y * (h * (1.0f / 6.0f));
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
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5,
                "conv and add must be 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(),
                "input shapes must match");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3D contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial_volume =
        conv.size(2) * conv.size(3) * conv.size(4);
    const long long spatial_count = batch * spatial_volume;

    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty_like(
        conv, torch::MemoryFormat::ChannelsLast3d);

    if (spatial_count == 0 || channels == 0) {
        return out;
    }

    const dim3 grid(
        (unsigned int)((spatial_count + TILE - 1) / TILE),
        (unsigned int)((channels + TILE - 1) / TILE));
    constexpr int threads = TILE * TILE;

    fused_epilogue_channels_last_kernel<<<
        grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial_volume,
            spatial_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_fused_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
    extra_cuda_cflags=["-O3"],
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

        # Keep the transposed-convolution weights in channels-last-3D format.
        self.conv_transpose.weight.data = self.conv_transpose.weight.data.contiguous(
            memory_format=torch.channels_last_3d
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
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

        # cuDNN normally preserves the channels-last-3D output format here.
        # Ensure the epilogue receives that layout if a backend returns otherwise.
        if not conv.is_contiguous(memory_format=torch.channels_last_3d):
            conv = conv.contiguous(memory_format=torch.channels_last_3d)

        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
