import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
#include <torch/extension.h>

torch::Tensor batch_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor identity,
    bool training,
    double momentum,
    bool cumulative_momentum,
    double eps,
    int64_t mode);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int kThreads = 256;
constexpr int kChunk = 4096;

__global__ void bn_partial_stats_kernel(
    const float* __restrict__ input,
    float* __restrict__ partial,
    int64_t n,
    int64_t c_count,
    int64_t hw,
    int chunks) {
    const int block = blockIdx.x;
    const int c = block / chunks;
    const int chunk = block % chunks;
    const int64_t count = n * hw;
    const int64_t base = static_cast<int64_t>(chunk) * kChunk;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < kChunk / kThreads; ++i) {
        const int64_t k = base + threadIdx.x + static_cast<int64_t>(i) * kThreads;
        if (k < count) {
            const int64_t batch = k / hw;
            const int64_t spatial = k - batch * hw;
            const int64_t offset = batch * c_count * hw + c * hw + spatial;
            const float x = input[offset];
            sum += x;
            sum_sq += x * x;
        }
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t offset = (static_cast<int64_t>(c) * chunks + chunk) * 2;
        partial[offset] = sums[0];
        partial[offset + 1] = sums_sq[0];
    }
}

__global__ void bn_finalize_stats_kernel(
    const float* __restrict__ partial,
    float* __restrict__ mean,
    float* __restrict__ invstd,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    const int64_t* __restrict__ num_batches_tracked,
    int chunks,
    int64_t count,
    float momentum,
    bool cumulative_momentum,
    float eps) {
    const int c = blockIdx.x;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int p = threadIdx.x; p < chunks; p += blockDim.x) {
        const int64_t offset = (static_cast<int64_t>(c) * chunks + p) * 2;
        sum += partial[offset];
        sum_sq += partial[offset + 1];
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float inv_count = 1.0f / static_cast<float>(count);
        const float channel_mean = sums[0] * inv_count;
        const float variance = fmaxf(
            sums_sq[0] * inv_count - channel_mean * channel_mean, 0.0f);

        mean[c] = channel_mean;
        invstd[c] = rsqrtf(variance + eps);

        float unbiased_var = variance;
        if (count > 1) {
            unbiased_var *= static_cast<float>(count) /
                            static_cast<float>(count - 1);
        }

        const float m = cumulative_momentum
            ? 1.0f / static_cast<float>(*num_batches_tracked)
            : momentum;
        running_mean[c] = (1.0f - m) * running_mean[c] + m * channel_mean;
        running_var[c] = (1.0f - m) * running_var[c] + m * unbiased_var;
    }
}

__global__ void bn_apply_train_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ mean,
    const float* __restrict__ invstd,
    const float* __restrict__ identity,
    float* __restrict__ output,
    int64_t total,
    int64_t c_count,
    int64_t hw,
    int mode) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>((idx / hw) % c_count);
    float y = (input[idx] - mean[c]) * invstd[c];
    y = y * weight[c] + bias[c];

    if (mode == 1) {
        y = y > 0.0f ? y : 0.0f;
    } else if (mode == 2) {
        y += identity[idx];
        y = y > 0.0f ? y : 0.0f;
    }
    output[idx] = y;
}

__global__ void bn_apply_eval_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    const float* __restrict__ identity,
    float* __restrict__ output,
    int64_t total,
    int64_t c_count,
    int64_t hw,
    float eps,
    int mode) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>((idx / hw) % c_count);
    const float invstd = rsqrtf(running_var[c] + eps);
    float y = (input[idx] - running_mean[c]) * invstd;
    y = y * weight[c] + bias[c];

    if (mode == 1) {
        y = y > 0.0f ? y : 0.0f;
    } else if (mode == 2) {
        y += identity[idx];
        y = y > 0.0f ? y : 0.0f;
    }
    output[idx] = y;
}

torch::Tensor batch_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor identity,
    bool training,
    double momentum,
    bool cumulative_momentum,
    double eps,
    int64_t mode) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(input.dim() == 4 && input.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "affine parameters must be CUDA float32 tensors");

    c10::cuda::CUDAGuard device_guard(input.device());
    const int64_t n = input.size(0);
    const int64_t c = input.size(1);
    const int64_t hw = input.size(2) * input.size(3);
    const int64_t total = input.numel();
    auto output = torch::empty_like(input);
    if (total == 0) return output;

    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);

    if (training) {
        TORCH_CHECK(running_mean.is_cuda() && running_var.is_cuda(),
                    "training requires CUDA running-stat buffers");
        const int64_t count = n * hw;
        const int chunks = static_cast<int>((count + kChunk - 1) / kChunk);

        auto partial = torch::empty({c, chunks, 2}, input.options());
        auto mean = torch::empty({c}, input.options());
        auto invstd = torch::empty({c}, input.options());

        bn_partial_stats_kernel<<<c * chunks, kThreads, 0, stream>>>(
            input.data_ptr<float>(), partial.data_ptr<float>(), n, c, hw, chunks);
        bn_finalize_stats_kernel<<<c, kThreads, 0, stream>>>(
            partial.data_ptr<float>(),
            mean.data_ptr<float>(),
            invstd.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            chunks,
            count,
            static_cast<float>(momentum),
            cumulative_momentum,
            static_cast<float>(eps));
        bn_apply_train_kernel<<<blocks, kThreads, 0, stream>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            mean.data_ptr<float>(),
            invstd.data_ptr<float>(),
            identity.data_ptr<float>(),
            output.data_ptr<float>(),
            total,
            c,
            hw,
            static_cast<int>(mode));
    } else {
        bn_apply_eval_kernel<<<blocks, kThreads, 0, stream>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            identity.data_ptr<float>(),
            output.data_ptr<float>(),
            total,
            c,
            hw,
            static_cast<float>(eps),
            static_cast<int>(mode));
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_bn_ext = load_inline(
    name="custom_batch_norm_ext_v2",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["batch_norm_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _custom_bn(x, bn, mode=0, identity=None):
    if identity is None:
        identity = x.new_empty((0,))

    if bn.training:
        bn.num_batches_tracked.add_(1)
        momentum = 0.0 if bn.momentum is None else float(bn.momentum)
        cumulative_momentum = bn.momentum is None
    else:
        momentum = 0.0
        cumulative_momentum = False

    return _bn_ext.batch_norm_cuda(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        bn.num_batches_tracked,
        identity,
        bn.training,
        momentum,
        cumulative_momentum,
        bn.eps,
        mode,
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
        out = _custom_bn(out, self.bn1, mode=1)

        out = self.conv2(out)
        identity = self.downsample[0](x)
        identity = _custom_bn(identity, self.downsample[1], mode=0)

        return _custom_bn(out, self.bn2, mode=2, identity=identity)


def get_inputs():
    return [torch.rand(10, 3, 224, 224)]


def get_init_inputs():
    return [3, 64, 1]
