import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor bn_relu_cuda(torch::Tensor x, torch::Tensor scale, torch::Tensor shift);
torch::Tensor bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor scale_a,
    torch::Tensor shift_a,
    torch::Tensor scale_b,
    torch::Tensor shift_b
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bn_relu", &bn_relu_cuda, "BatchNorm affine and ReLU");
    m.def("bn_add_relu", &bn_add_relu_cuda, "BatchNorm affine, residual add, and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void bn_relu_kernel(
    const float* x,
    const float* scale,
    const float* shift,
    float* out,
    int64_t n,
    int64_t channels,
    int64_t spatial
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t c = (i / spatial) % channels;
        const float value = x[i] * scale[c] + shift[c];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

__global__ void bn_add_relu_kernel(
    const float* a,
    const float* b,
    const float* scale_a,
    const float* shift_a,
    const float* scale_b,
    const float* shift_b,
    float* out,
    int64_t n,
    int64_t channels,
    int64_t spatial
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t c = (i / spatial) % channels;
        const float value_a = a[i] * scale_a[c] + shift_a[c];
        const float value_b = b[i] * scale_b[c] + shift_b[c];
        const float value = value_a + value_b;
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

torch::Tensor bn_relu_cuda(torch::Tensor x, torch::Tensor scale, torch::Tensor shift) {
    TORCH_CHECK(x.is_cuda() && scale.is_cuda() && shift.is_cuda(), "tensors must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 4, "input must be four-dimensional");

    c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t n = x.numel();
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    TORCH_CHECK(scale.numel() == channels && shift.numel() == channels, "invalid affine coefficient sizes");

    auto out = torch::empty(x.sizes(), x.options());
    if (n > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        bn_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream(x.get_device())>>>(
            x.data_ptr<float>(),
            scale.data_ptr<float>(),
            shift.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            channels,
            spatial
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor scale_a,
    torch::Tensor shift_a,
    torch::Tensor scale_b,
    torch::Tensor shift_b
) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat, "inputs must be float32");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(a.dim() == 4 && b.dim() == 4, "inputs must be four-dimensional");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");

    c10::cuda::CUDAGuard device_guard(a.device());
    const int64_t n = a.numel();
    const int64_t channels = a.size(1);
    const int64_t spatial = a.size(2) * a.size(3);
    TORCH_CHECK(
        scale_a.numel() == channels && shift_a.numel() == channels &&
        scale_b.numel() == channels && shift_b.numel() == channels,
        "invalid affine coefficient sizes"
    );

    auto out = torch::empty(a.sizes(), a.options());
    if (n > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        bn_add_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream(a.get_device())>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            scale_a.data_ptr<float>(),
            shift_a.data_ptr<float>(),
            scale_b.data_ptr<float>(),
            shift_b.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            channels,
            spatial
        );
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
            name="residual_bn_add_relu_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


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
        self._affine_cache = {}

    def _get_eval_affine(self, name, bn):
        tensors = (bn.weight, bn.bias, bn.running_mean, bn.running_var)
        signature = (
            float(bn.eps),
            tuple(
                (id(t), t._version, t.device, t.dtype)
                for t in tensors
            ),
        )
        cached = self._affine_cache.get(name)
        if cached is None or cached[0] != signature:
            with torch.no_grad():
                scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
                shift = bn.bias - bn.running_mean * scale
                scale = scale.contiguous()
                shift = shift.contiguous()
            cached = (signature, scale, shift)
            self._affine_cache[name] = cached
        return cached[1], cached[2]

    def forward(self, x):
        ext = _get_fused_ext()

        identity = self.downsample[0](x)
        out = self.conv1(x)

        scale1, shift1 = self._get_eval_affine("bn1", self.bn1)
        out = ext.bn_relu(out, scale1, shift1)

        out = self.conv2(out)
        scale2, shift2 = self._get_eval_affine("bn2", self.bn2)
        scale_id, shift_id = self._get_eval_affine("downsample_bn", self.downsample[1])

        return ext.bn_add_relu(out, identity, scale2, shift2, scale_id, shift_id)
