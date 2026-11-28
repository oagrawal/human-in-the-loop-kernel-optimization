import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor batch_norm_relu_cuda(
    torch::Tensor x,
    torch::Tensor mean,
    torch::Tensor var,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);

torch::Tensor fused_bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor mean_a,
    torch::Tensor var_a,
    torch::Tensor weight_a,
    torch::Tensor bias_a,
    double eps_a,
    torch::Tensor b,
    torch::Tensor mean_b,
    torch::Tensor var_b,
    torch::Tensor weight_b,
    torch::Tensor bias_b,
    double eps_b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_norm_relu", &batch_norm_relu_cuda);
    m.def("fused_bn_add_relu", &fused_bn_add_relu_cuda);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void batch_norm_relu_kernel(
    const float* x,
    const float* mean,
    const float* var,
    const float* weight,
    const float* bias,
    float* out,
    int64_t n,
    int64_t channels,
    int64_t spatial,
    float eps)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t c = (i / spatial) % channels;
        const float normalized = (x[i] - mean[c]) * rsqrtf(var[c] + eps);
        const float value = normalized * weight[c] + bias[c];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

__global__ void fused_bn_add_relu_kernel(
    const float* a,
    const float* mean_a,
    const float* var_a,
    const float* weight_a,
    const float* bias_a,
    float eps_a,
    const float* b,
    const float* mean_b,
    const float* var_b,
    const float* weight_b,
    const float* bias_b,
    float eps_b,
    float* out,
    int64_t n,
    int64_t channels,
    int64_t spatial)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int64_t c = (i / spatial) % channels;

        const float a_norm = (a[i] - mean_a[c]) * rsqrtf(var_a[c] + eps_a);
        const float b_norm = (b[i] - mean_b[c]) * rsqrtf(var_b[c] + eps_b);

        const float a_value = a_norm * weight_a[c] + bias_a[c];
        const float b_value = b_norm * weight_b[c] + bias_b[c];
        const float value = a_value + b_value;
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

static void check_vector(const torch::Tensor& v, const torch::Tensor& x) {
    TORCH_CHECK(
        v.is_cuda() && v.scalar_type() == at::kFloat && v.is_contiguous(),
        "BatchNorm parameters must be contiguous CUDA float32 tensors");
    TORCH_CHECK(v.device() == x.device(),
                "BatchNorm parameters and input must share a device");
}

torch::Tensor batch_norm_relu_cuda(
    torch::Tensor x,
    torch::Tensor mean,
    torch::Tensor var,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous(),
                "input must be a contiguous CUDA float32 tensor");
    check_vector(mean, x);
    check_vector(var, x);
    check_vector(weight, x);
    check_vector(bias, x);

    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n > 0) {
        const int64_t channels = x.size(1);
        const int64_t spatial = x.size(2) * x.size(3);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        batch_norm_relu_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(x.get_device())
        >>>(
            x.data_ptr<float>(),
            mean.data_ptr<float>(),
            var.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            channels,
            spatial,
            static_cast<float>(eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor fused_bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor mean_a,
    torch::Tensor var_a,
    torch::Tensor weight_a,
    torch::Tensor bias_a,
    double eps_a,
    torch::Tensor b,
    torch::Tensor mean_b,
    torch::Tensor var_b,
    torch::Tensor weight_b,
    torch::Tensor bias_b,
    double eps_b)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "inputs must share a device");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");

    check_vector(mean_a, a);
    check_vector(var_a, a);
    check_vector(weight_a, a);
    check_vector(bias_a, a);
    check_vector(mean_b, a);
    check_vector(var_b, a);
    check_vector(weight_b, a);
    check_vector(bias_b, a);

    c10::cuda::CUDAGuard guard(a.device());
    auto out = torch::empty_like(a);
    const int64_t n = a.numel();

    if (n > 0) {
        const int64_t channels = a.size(1);
        const int64_t spatial = a.size(2) * a.size(3);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fused_bn_add_relu_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(a.get_device())
        >>>(
            a.data_ptr<float>(),
            mean_a.data_ptr<float>(),
            var_a.data_ptr<float>(),
            weight_a.data_ptr<float>(),
            bias_a.data_ptr<float>(),
            static_cast<float>(eps_a),
            b.data_ptr<float>(),
            mean_b.data_ptr<float>(),
            var_b.data_ptr<float>(),
            weight_b.data_ptr<float>(),
            bias_b.data_ptr<float>(),
            static_cast<float>(eps_b),
            out.data_ptr<float>(),
            n,
            channels,
            spatial);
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
            name="residual_add_relu_batchnorm_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


def _batch_norm_stats(bn, x):
    """Return forward statistics and update running statistics when applicable."""
    if not bn.training and bn.track_running_stats:
        return bn.running_mean, bn.running_var

    count = x.size(0) * x.size(2) * x.size(3)
    if count <= 1:
        raise ValueError("Expected more than 1 value per channel when training")

    var, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)

    if bn.track_running_stats:
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                factor = 1.0 / float(bn.num_batches_tracked.item())
            else:
                factor = bn.momentum

            unbiased_var = var.detach() * (count / (count - 1))
            bn.running_mean.mul_(1.0 - factor).add_(mean.detach(), alpha=factor)
            bn.running_var.mul_(1.0 - factor).add_(unbiased_var, alpha=factor)

    return mean.detach(), var.detach()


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
        ext = _get_fused_ext()

        identity = self.downsample[0](x)
        out = self.conv1(x)

        mean1, var1 = _batch_norm_stats(self.bn1, out)
        out = ext.batch_norm_relu(
            out,
            mean1.contiguous(),
            var1.contiguous(),
            self.bn1.weight.contiguous(),
            self.bn1.bias.contiguous(),
            self.bn1.eps,
        )

        out = self.conv2(out)

        mean2, var2 = _batch_norm_stats(self.bn2, out)
        mean_id, var_id = _batch_norm_stats(self.downsample[1], identity)

        return ext.fused_bn_add_relu(
            out,
            mean2.contiguous(),
            var2.contiguous(),
            self.bn2.weight.contiguous(),
            self.bn2.bias.contiguous(),
            self.bn2.eps,
            identity,
            mean_id.contiguous(),
            var_id.contiguous(),
            self.downsample[1].weight.contiguous(),
            self.downsample[1].bias.contiguous(),
            self.downsample[1].eps,
        )
