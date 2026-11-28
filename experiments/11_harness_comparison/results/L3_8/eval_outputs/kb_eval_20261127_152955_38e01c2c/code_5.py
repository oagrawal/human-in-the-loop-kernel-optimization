import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_bn_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor residual,
    bool has_residual,
    bool training,
    bool relu,
    double eps,
    double momentum);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_bn_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int64_t* __restrict__ num_batches_tracked,
    const float* __restrict__ residual,
    float* __restrict__ y,
    int64_t channels,
    int64_t spatial,
    int64_t count,
    bool has_residual,
    bool training,
    bool relu,
    float eps,
    float momentum) {

    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float means[256];
    __shared__ float m2s[256];
    __shared__ int64_t counts[256];

    float mean;
    float variance;

    if (training) {
        float local_mean = 0.0f;
        float local_m2 = 0.0f;
        int64_t local_count = 0;

        // Per-thread Welford accumulation.
        for (int64_t p = tid; p < count; p += blockDim.x) {
            const int64_t n = p / spatial;
            const int64_t s = p - n * spatial;
            const int64_t idx = (n * channels + c) * spatial + s;
            const float value = x[idx];

            ++local_count;
            const float delta = value - local_mean;
            local_mean += delta / static_cast<float>(local_count);
            const float delta2 = value - local_mean;
            local_m2 += delta * delta2;
        }

        means[tid] = local_mean;
        m2s[tid] = local_m2;
        counts[tid] = local_count;
        __syncthreads();

        // Merge thread-local Welford statistics.
        for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                const int64_t na_i = counts[tid];
                const int64_t nb_i = counts[tid + offset];
                if (nb_i != 0) {
                    const float na = static_cast<float>(na_i);
                    const float nb = static_cast<float>(nb_i);
                    const float total = na + nb;
                    const float delta = means[tid + offset] - means[tid];
                    means[tid] += delta * (nb / total);
                    m2s[tid] += m2s[tid + offset] +
                                delta * delta * (na * nb / total);
                    counts[tid] = na_i + nb_i;
                }
            }
            __syncthreads();
        }

        mean = means[0];
        variance = fmaxf(m2s[0] / static_cast<float>(count), 0.0f);

        if (tid == 0) {
            const float unbiased_var =
                count > 1
                    ? variance * (static_cast<float>(count) /
                                  static_cast<float>(count - 1))
                    : variance;
            running_mean[c] =
                (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] =
                (1.0f - momentum) * running_var[c] + momentum * unbiased_var;

            if (c == 0) {
                num_batches_tracked[0] += 1;
            }
        }
    } else {
        mean = running_mean[c];
        variance = running_var[c];
    }

    const float scale = weight[c] * rsqrtf(variance + eps);
    const float shift = bias[c] - mean * scale;

    for (int64_t p = tid; p < count; p += blockDim.x) {
        const int64_t n = p / spatial;
        const int64_t s = p - n * spatial;
        const int64_t idx = (n * channels + c) * spatial + s;

        float value = x[idx] * scale + shift;
        if (has_residual) {
            value += residual[idx];
        }
        if (relu && value < 0.0f) {
            value = 0.0f;
        }
        y[idx] = value;
    }
}

torch::Tensor fused_bn_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor residual,
    bool has_residual,
    bool training,
    bool relu,
    double eps,
    double momentum) {

    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda() &&
                num_batches_tracked.is_cuda(),
                "BatchNorm parameters and buffers must be CUDA tensors");

    if (has_residual) {
        TORCH_CHECK(residual.is_cuda() &&
                    residual.scalar_type() == torch::kFloat32 &&
                    residual.sizes() == x.sizes() &&
                    residual.is_contiguous(),
                    "residual must be a contiguous CUDA tensor matching input");
    }

    const int64_t n = x.size(0);
    const int64_t c = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t count = n * spatial;

    TORCH_CHECK(count > 0, "BatchNorm input must contain elements");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    constexpr int threads = 256;

    fused_bn_kernel<<<static_cast<unsigned int>(c), threads, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        num_batches_tracked.data_ptr<int64_t>(),
        residual.data_ptr<float>(),
        y.data_ptr<float>(),
        c,
        spatial,
        count,
        has_residual,
        training,
        relu,
        static_cast<float>(eps),
        static_cast<float>(momentum));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_bn_ext = load_inline(
    name="resnet_fused_batchnorm_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["fused_bn_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _custom_bn(x, bn, relu=False, residual=None):
    has_residual = residual is not None
    residual_arg = residual if has_residual else x

    # BatchNorm uses a cumulative average when momentum is None.
    if bn.training and bn.momentum is None:
        momentum = 1.0 / (int(bn.num_batches_tracked.item()) + 1)
    else:
        momentum = 0.1 if bn.momentum is None else bn.momentum

    return _bn_ext.fused_bn_cuda(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        bn.num_batches_tracked,
        residual_arg,
        has_residual,
        bn.training,
        relu,
        bn.eps,
        momentum,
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

    def forward(self, x):
        out = self.conv1(x)
        out = _custom_bn(out, self.bn1, relu=True)

        out = self.conv2(out)
        identity = self.downsample[0](x)
        identity = _custom_bn(identity, self.downsample[1])

        return _custom_bn(out, self.bn2, relu=True, residual=identity)
