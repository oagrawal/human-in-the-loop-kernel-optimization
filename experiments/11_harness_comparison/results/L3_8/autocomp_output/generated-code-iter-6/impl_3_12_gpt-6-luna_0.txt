import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_residual_relu_cpp = r"""
torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b);
"""

_residual_relu_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void residual_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = a[idx] + b[idx];
        out[idx] = (sum < 0.0f) ? 0.0f : sum;
    }
}

torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "inputs must be contiguous");

    auto out = torch::empty(a.sizes(), a.options());
    const int64_t size = a.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);

    if (blocks > 0) {
        residual_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_residual_relu_ext = load_inline(
    name="residual_relu_fused_ext",
    cpp_sources=_residual_relu_cpp,
    cuda_sources=_residual_relu_cuda,
    functions=["residual_relu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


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

        self._downsample_stream = None
        self._downsample_stream_device = None

    def forward(self, x):
        if (
            self._downsample_stream is None
            or self._downsample_stream_device != x.device
        ):
            self._downsample_stream = torch.cuda.Stream(device=x.device)
            self._downsample_stream_device = x.device

        main_stream = torch.cuda.current_stream(device=x.device)
        downsample_stream = self._downsample_stream

        # The shortcut reads x, so wait for prior work on the main stream.
        downsample_stream.wait_stream(main_stream)
        with torch.cuda.stream(downsample_stream):
            identity = self.downsample(x)
            x.record_stream(downsample_stream)

        # Run the main branch while the shortcut branch is in flight.
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        # The residual kernel must wait for the shortcut result.
        main_stream.wait_stream(downsample_stream)
        identity.record_stream(main_stream)
        return _residual_relu_ext.residual_relu_cuda(out, identity)
