import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

torch::Tensor fused_add_relu(torch::Tensor a, torch::Tensor b) {
    return fused_add_relu_cuda(a, b);
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_add_relu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t n,
    int64_t n4)
{
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < n4) {
        const float4 av = reinterpret_cast<const float4*>(a)[i];
        const float4 bv = reinterpret_cast<const float4*>(b)[i];

        float4 v;
        v.x = av.x + bv.x;
        v.y = av.y + bv.y;
        v.z = av.z + bv.z;
        v.w = av.w + bv.w;

        v.x = (v.x < 0.0f) ? 0.0f : v.x;
        v.y = (v.y < 0.0f) ? 0.0f : v.y;
        v.z = (v.z < 0.0f) ? 0.0f : v.z;
        v.w = (v.w < 0.0f) ? 0.0f : v.w;

        reinterpret_cast<float4*>(out)[i] = v;
    } else if (i == n4) {
        for (int64_t j = n4 * 4; j < n; ++j) {
            const float v = a[j] + b[j];
            out[j] = (v < 0.0f) ? 0.0f : v;
        }
    }
}

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        a.scalar_type() == torch::kFloat32 &&
        b.scalar_type() == torch::kFloat32,
        "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(
        a.is_contiguous() && b.is_contiguous(),
        "inputs must be contiguous");

    auto out = torch::empty_like(a);
    const int64_t n = a.numel();
    if (n == 0) {
        return out;
    }

    const int64_t n4 = n / 4;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n4 + 1 + threads - 1) / threads);

    fused_add_relu_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(a.get_device())>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            n4);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_fused_ops = None


def _get_fused_ops():
    global _fused_ops
    if _fused_ops is None:
        _fused_ops = load_inline(
            name="residual_add_relu_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_add_relu"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _fused_ops


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels * self.expansion,
                kernel_size=1,
                stride=stride,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        return _get_fused_ops().fused_add_relu(out, identity)
