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

// All tensors are contiguous NCDHW, so each thread reads and writes the
// convolution result and residual at the same linear spatial index.
__global__ void fused_epilogue_ncdhw(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial)
{
    const long long n = static_cast<long long>(blockIdx.z);
    const long long c = static_cast<long long>(blockIdx.y);
    const long long s =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (s < spatial) {
        const long long idx = (n * channels + c) * spatial + s;
        const float y = (conv[idx] + bias[c]) + add[idx];
        out[idx] = activate_value(y);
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
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial =
        static_cast<long long>(conv.size(2)) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match output channels");

    auto out = torch::empty(conv.sizes(), conv.options());
    if (conv.numel() == 0) {
        return out;
    }

    constexpr int threads = 256;
    const long long spatial_tiles = (spatial + threads - 1) / threads;
    const dim3 grid(
        static_cast<unsigned int>(spatial_tiles),
        static_cast<unsigned int>(channels),
        static_cast<unsigned int>(batch));

    fused_epilogue_ncdhw<<<grid, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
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
    name="conv_transpose3d_ncdhw_fused_epilogue",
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

        # Keep the convolution weights in the default contiguous layout.
        self.conv_transpose.weight.data = (
            self.conv_transpose.weight.detach().contiguous()
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_contiguous = x.contiguous()
        conv = F.conv_transpose3d(
            x_contiguous,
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
