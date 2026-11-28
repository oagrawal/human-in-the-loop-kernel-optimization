import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
void bn_partial_cuda(
    torch::Tensor x, torch::Tensor partial,
    int64_t channels, int64_t spatial, int64_t m, int64_t chunks);

void bn_finalize_cuda(
    torch::Tensor partial, torch::Tensor stats,
    torch::Tensor running_mean, torch::Tensor running_var,
    int64_t channels, int64_t m, int64_t chunks,
    double eps, double momentum, bool training);

torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor stats,
    torch::Tensor weight, torch::Tensor bias,
    int64_t channels, int64_t spatial);

torch::Tensor residual_bn_relu_cuda(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor stats_x, torch::Tensor weight_x, torch::Tensor bias_x,
    torch::Tensor stats_residual, torch::Tensor weight_residual,
    torch::Tensor bias_residual,
    int64_t channels, int64_t spatial);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kThreads = 256;

__global__ void bn_partial_kernel(
    const float* x, float* partial,
    int64_t channels, int64_t spatial, int64_t m, int64_t chunks) {
    const int64_t chunk = blockIdx.x;
    const int64_t c = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t i = chunk * kThreads + tid;

    float v = 0.0f;
    if (i < m) {
        const int64_t n = i / spatial;
        const int64_t s = i - n * spatial;
        v = x[n * channels * spatial + c * spatial + s];
    }

    __shared__ float sums[kThreads];
    __shared__ float squares[kThreads];
    sums[tid] = v;
    squares[tid] = v * v;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            squares[tid] += squares[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t base = (c * chunks + chunk) * 2;
        partial[base] = sums[0];
        partial[base + 1] = squares[0];
    }
}

__global__ void bn_finalize_kernel(
    const float* partial, float* stats,
    float* running_mean, float* running_var,
    int64_t m, int64_t chunks, double eps, double momentum,
    bool training) {
    const int64_t c = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float sums[kThreads];
    __shared__ float squares[kThreads];

    float sum = 0.0f;
    float sq = 0.0f;
    if (training) {
        for (int64_t j = tid; j < chunks; j += kThreads) {
            const int64_t base = (c * chunks + j) * 2;
            sum += partial[base];
            sq += partial[base + 1];
        }
    }

    sums[tid] = sum;
    squares[tid] = sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            squares[tid] += squares[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean;
        float var;

        if (training) {
            mean = sums[0] / static_cast<float>(m);
            var = squares[0] / static_cast<float>(m) - mean * mean;
            var = var > 0.0f ? var : 0.0f;

            const float mom = static_cast<float>(momentum);
            running_mean[c] = (1.0f - mom) * running_mean[c] + mom * mean;

            const float unbiased_var =
                m > 1 ? var * (static_cast<float>(m) /
                               static_cast<float>(m - 1))
                      : var;
            running_var[c] =
                (1.0f - mom) * running_var[c] + mom * unbiased_var;
        } else {
            mean = running_mean[c];
            var = running_var[c];
        }

        stats[c * 2] = mean;
        stats[c * 2 + 1] = rsqrtf(var + static_cast<float>(eps));
    }
}

__global__ void bn_apply_kernel(
    const float* x, const float* stats,
    const float* weight, const float* bias, float* out,
    int64_t size, int64_t channels, int64_t spatial) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int64_t c = (idx / spatial) % channels;
    float y = (x[idx] - stats[c * 2]) * stats[c * 2 + 1] * weight[c] + bias[c];
    if (y < 0.0f) y = 0.0f;
    out[idx] = y;
}

__global__ void residual_bn_apply_kernel(
    const float* x, const float* residual,
    const float* stats_x, const float* weight_x, const float* bias_x,
    const float* stats_r, const float* weight_r, const float* bias_r,
    float* out, int64_t size, int64_t channels, int64_t spatial) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int64_t c = (idx / spatial) % channels;
    const float y =
        (x[idx] - stats_x[c * 2]) * stats_x[c * 2 + 1] *
            weight_x[c] + bias_x[c];
    const float r =
        (residual[idx] - stats_r[c * 2]) * stats_r[c * 2 + 1] *
            weight_r[c] + bias_r[c];

    const float sum = y + r;
    out[idx] = sum < 0.0f ? 0.0f : sum;
}

void bn_partial_cuda(
    torch::Tensor x, torch::Tensor partial,
    int64_t channels, int64_t spatial, int64_t m, int64_t chunks) {
    bn_partial_kernel<<<dim3(chunks, channels), kThreads, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), partial.data_ptr<float>(),
        channels, spatial, m, chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void bn_finalize_cuda(
    torch::Tensor partial, torch::Tensor stats,
    torch::Tensor running_mean, torch::Tensor running_var,
    int64_t channels, int64_t m, int64_t chunks,
    double eps, double momentum, bool training) {
    const float* partial_ptr =
        training ? partial.data_ptr<float>() : nullptr;
    bn_finalize_kernel<<<channels, kThreads, 0,
                         at::cuda::getCurrentCUDAStream()>>>(
        partial_ptr, stats.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        m, chunks, eps, momentum, training);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor stats,
    torch::Tensor weight, torch::Tensor bias,
    int64_t channels, int64_t spatial) {
    auto out = torch::empty_like(x);
    const int64_t size = x.numel();
    const int blocks = static_cast<int>((size + kThreads - 1) / kThreads);
    bn_apply_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), stats.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        size, channels, spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor residual_bn_relu_cuda(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor stats_x, torch::Tensor weight_x, torch::Tensor bias_x,
    torch::Tensor stats_residual, torch::Tensor weight_residual,
    torch::Tensor bias_residual,
    int64_t channels, int64_t spatial) {
    auto out = torch::empty_like(x);
    const int64_t size = x.numel();
    const int blocks = static_cast<int>((size + kThreads - 1) / kThreads);
    residual_bn_apply_kernel<<<blocks, kThreads, 0,
                               at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), residual.data_ptr<float>(),
        stats_x.data_ptr<float>(), weight_x.data_ptr<float>(),
        bias_x.data_ptr<float>(), stats_residual.data_ptr<float>(),
        weight_residual.data_ptr<float>(), bias_residual.data_ptr<float>(),
        out.data_ptr<float>(), size, channels, spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_bn_ext = load_inline(
    name="residual_block_fused_batch_norm_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=[
        "bn_partial_cuda",
        "bn_finalize_cuda",
        "bn_relu_cuda",
        "residual_bn_relu_cuda",
    ],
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

    @staticmethod
    def _batch_norm_stats(x, bn):
        channels = x.shape[1]
        spatial = x.shape[2] * x.shape[3]
        m = x.shape[0] * spatial
        stats = torch.empty((channels, 2), device=x.device, dtype=x.dtype)

        if bn.training:
            bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                momentum = 1.0 / float(bn.num_batches_tracked.item())
            else:
                momentum = float(bn.momentum)

            chunks = (m + 255) // 256
            partial = torch.empty(
                (channels, chunks, 2), device=x.device, dtype=x.dtype
            )
            _bn_ext.bn_partial_cuda(
                x, partial, channels, spatial, m, chunks
            )
        else:
            momentum = 0.0
            chunks = 0
            partial = torch.empty((0,), device=x.device, dtype=x.dtype)

        _bn_ext.bn_finalize_cuda(
            partial, stats, bn.running_mean, bn.running_var,
            channels, m, chunks, bn.eps, momentum, bn.training
        )
        return stats

    def forward(self, x):
        out = self.conv1(x)
        stats1 = self._batch_norm_stats(out, self.bn1)
        out = _bn_ext.bn_relu_cuda(
            out, stats1, self.bn1.weight, self.bn1.bias,
            out.shape[1], out.shape[2] * out.shape[3]
        )

        out = self.conv2(out)
        identity = self.downsample[0](x)

        stats2 = self._batch_norm_stats(out, self.bn2)
        stats_identity = self._batch_norm_stats(identity, self.downsample[1])

        return _bn_ext.residual_bn_relu_cuda(
            out, identity,
            stats2, self.bn2.weight, self.bn2.bias,
            stats_identity, self.downsample[1].weight,
            self.downsample[1].bias,
            out.shape[1], out.shape[2] * out.shape[3]
        )
