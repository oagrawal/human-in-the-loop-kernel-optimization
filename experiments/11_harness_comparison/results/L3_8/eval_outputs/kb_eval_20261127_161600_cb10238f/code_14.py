import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor mean, torch::Tensor var,
    torch::Tensor weight, torch::Tensor bias, double eps);

torch::Tensor bn_residual_relu_cuda(
    torch::Tensor main, torch::Tensor skip,
    torch::Tensor mean1, torch::Tensor var1,
    torch::Tensor weight1, torch::Tensor bias1, double eps1,
    torch::Tensor mean2, torch::Tensor var2,
    torch::Tensor weight2, torch::Tensor bias2, double eps2);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void bn_relu_kernel(
    const float* x, const float* mean, const float* var,
    const float* weight, const float* bias, float* out,
    int64_t size, int64_t channels, int64_t spatial, float eps) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        const int64_t c = (idx / spatial) % channels;
        float y = (x[idx] - mean[c]) * rsqrtf(var[c] + eps);
        y = y * weight[c] + bias[c];
        out[idx] = y < 0.0f ? 0.0f : y;
    }
}

__global__ void bn_residual_relu_kernel(
    const float* main, const float* skip,
    const float* mean1, const float* var1,
    const float* weight1, const float* bias1, float eps1,
    const float* mean2, const float* var2,
    const float* weight2, const float* bias2, float eps2,
    float* out, int64_t size, int64_t channels, int64_t spatial) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        const int64_t c = (idx / spatial) % channels;

        float a = (main[idx] - mean1[c]) * rsqrtf(var1[c] + eps1);
        a = a * weight1[c] + bias1[c];

        float b = (skip[idx] - mean2[c]) * rsqrtf(var2[c] + eps2);
        b = b * weight2[c] + bias2[c];

        const float y = a + b;
        out[idx] = y < 0.0f ? 0.0f : y;
    }
}

torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor mean, torch::Tensor var,
    torch::Tensor weight, torch::Tensor bias, double eps) {
    auto out = torch::empty_like(x);
    const int64_t size = x.numel();
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);

    bn_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        size, channels, spatial, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor bn_residual_relu_cuda(
    torch::Tensor main, torch::Tensor skip,
    torch::Tensor mean1, torch::Tensor var1,
    torch::Tensor weight1, torch::Tensor bias1, double eps1,
    torch::Tensor mean2, torch::Tensor var2,
    torch::Tensor weight2, torch::Tensor bias2, double eps2) {
    auto out = torch::empty_like(main);
    const int64_t size = main.numel();
    const int64_t channels = main.size(1);
    const int64_t spatial = main.size(2) * main.size(3);
    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);

    bn_residual_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        main.data_ptr<float>(), skip.data_ptr<float>(),
        mean1.data_ptr<float>(), var1.data_ptr<float>(),
        weight1.data_ptr<float>(), bias1.data_ptr<float>(), static_cast<float>(eps1),
        mean2.data_ptr<float>(), var2.data_ptr<float>(),
        weight2.data_ptr<float>(), bias2.data_ptr<float>(), static_cast<float>(eps2),
        out.data_ptr<float>(), size, channels, spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ext = load_inline(
    name="residual_block_fused_bn_ext",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["bn_relu_cuda", "bn_residual_relu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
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

    def forward(self, x):
        main = self.conv1(x)
        main = _fused_ext.bn_relu_cuda(
            main,
            self.bn1.running_mean,
            self.bn1.running_var,
            self.bn1.weight,
            self.bn1.bias,
            self.bn1.eps,
        )

        main = self.conv2(main)
        skip = self.downsample[0](x)

        return _fused_ext.bn_residual_relu_cuda(
            main,
            skip,
            self.bn2.running_mean,
            self.bn2.running_var,
            self.bn2.weight,
            self.bn2.bias,
            self.bn2.eps,
            self.downsample[1].running_mean,
            self.downsample[1].running_var,
            self.downsample[1].weight,
            self.downsample[1].bias,
            self.downsample[1].eps,
        )
