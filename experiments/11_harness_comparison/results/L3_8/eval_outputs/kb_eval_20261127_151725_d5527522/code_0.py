import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_relu", &add_relu_cuda, "Residual add + ReLU (CUDA)");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void add_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t n) {
    int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (i + 3 < n) {
        const float4 av = reinterpret_cast<const float4*>(a)[i / 4];
        const float4 bv = reinterpret_cast<const float4*>(b)[i / 4];
        float4 ov;
        ov.x = (av.x + bv.x <= 0.0f) ? 0.0f : av.x + bv.x;
        ov.y = (av.y + bv.y <= 0.0f) ? 0.0f : av.y + bv.y;
        ov.z = (av.z + bv.z <= 0.0f) ? 0.0f : av.z + bv.z;
        ov.w = (av.w + bv.w <= 0.0f) ? 0.0f : av.w + bv.w;
        reinterpret_cast<float4*>(out)[i / 4] = ov;
    } else {
        for (int64_t j = i; j < n; ++j) {
            const float v = a[j] + b[j];
            out[j] = (v <= 0.0f) ? 0.0f : v;
        }
    }
}

torch::Tensor add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "Inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "Input shapes must match");
    TORCH_CHECK(a.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                b.is_contiguous(at::MemoryFormat::ChannelsLast),
                "Inputs must be channels-last contiguous");

    auto out = torch::empty_like(a, at::MemoryFormat::Preserve);
    const int64_t n = a.numel();
    if (n == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));
    add_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_RESIDUAL_EXT = None


def _get_residual_extension():
    global _RESIDUAL_EXT
    if _RESIDUAL_EXT is None:
        _RESIDUAL_EXT = load_inline(
            name="channels_last_residual_add_relu",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _RESIDUAL_EXT


class _AddRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        result = _get_residual_extension().add_relu(a, b)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_out):
        (result,) = ctx.saved_tensors
        grad = grad_out * (result > 0).to(dtype=grad_out.dtype)
        return grad, grad


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels * self.expansion,
                kernel_size=1, stride=stride, bias=False
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

        self.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        return _AddRelu.apply(out, identity)
