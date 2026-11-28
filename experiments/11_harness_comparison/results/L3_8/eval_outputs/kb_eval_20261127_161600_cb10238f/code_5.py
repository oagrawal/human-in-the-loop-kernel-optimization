import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_relu", &fused_add_relu_cuda, "Fused residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void fused_add_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");

    c10::cuda::CUDAGuard device_guard(a.device());
    auto out = torch::empty(a.sizes(), a.options());
    const int64_t n = a.numel();

    if (n > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fused_add_relu_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(a.get_device())
        >>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_fused_ext = None


def _get_fused_ext():
    global _fused_ext
    if _fused_ext is None:
        _fused_ext = load_inline(
            name="residual_add_relu_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


def _fold_conv_bn_(conv, bn):
    """Fold an eval-mode BatchNorm into its preceding convolution in place."""
    if bn.running_mean is None or bn.running_var is None:
        raise RuntimeError("BatchNorm folding requires running statistics")

    with torch.no_grad():
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight if bn.affine else torch.ones_like(mean)
        beta = bn.bias if bn.affine else torch.zeros_like(mean)

        scale = gamma * torch.rsqrt(var + bn.eps)
        conv.weight.mul_(scale.reshape(-1, 1, 1, 1))

        old_bias = conv.bias if conv.bias is not None else torch.zeros_like(mean)
        folded_bias = beta + (old_bias - mean) * scale
        conv.bias = nn.Parameter(
            folded_bias,
            requires_grad=conv.weight.requires_grad,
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
        self._bn_folded = False

    def _fold_batch_norms(self):
        _fold_conv_bn_(self.conv1, self.bn1)
        _fold_conv_bn_(self.conv2, self.bn2)
        _fold_conv_bn_(self.downsample[0], self.downsample[1])

        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        self.downsample[1] = nn.Identity()
        self._bn_folded = True

    def forward(self, x):
        # Defer folding until evaluation so checkpoint weights and running
        # statistics have already been loaded.
        if not self.training and not self._bn_folded:
            self._fold_batch_norms()

        identity = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return _get_fused_ext().fused_add_relu(out, identity)
