import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
#include <torch/extension.h>

torch::Tensor batch_norm_inplace(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor residual,
    bool training,
    double momentum,
    double eps,
    bool apply_relu,
    bool add_residual);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int kThreads = 256;
constexpr int kPartialSize = 4096;
constexpr int kApplySize = 1024;

__global__ void batch_norm_partials_kernel(
    const float* x,
    float* partials,
    int64_t channels,
    int64_t spatial,
    int64_t count,
    int chunks) {
    const int64_t c = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t start = static_cast<int64_t>(chunk) * kPartialSize;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < kPartialSize; i += kThreads) {
        const int64_t k = start + i;
        if (k < count) {
            const int64_t n = k / spatial;
            const int64_t s = k - n * spatial;
            const int64_t offset = n * channels * spatial + c * spatial + s;
            const float value = x[offset];
            sum += value;
            sum_sq = fmaf(value, value, sum_sq);
        }
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t offset = (c * chunks + chunk) * 2;
        partials[offset] = sums[0];
        partials[offset + 1] = sums_sq[0];
    }
}

__global__ void bump_num_batches_kernel(int64_t* num_batches) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *num_batches += 1;
    }
}

__global__ void batch_norm_finalize_kernel(
    const float* partials,
    float* stats,
    float* running_mean,
    float* running_var,
    int64_t* num_batches,
    int64_t channels,
    int64_t count,
    int chunks,
    float momentum,
    float eps) {
    const int64_t c = blockIdx.x;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int p = tid; p < chunks; p += kThreads) {
        const int64_t offset = (c * chunks + p) * 2;
        sum += partials[offset];
        sum_sq += partials[offset + 1];
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float inv_count = 1.0f / static_cast<float>(count);
        const float mean = sums[0] * inv_count;
        float variance = sums_sq[0] * inv_count - mean * mean;
        variance = variance > 0.0f ? variance : 0.0f;

        const int64_t stats_offset = c * 2;
        stats[stats_offset] = mean;
        stats[stats_offset + 1] = rsqrtf(variance + eps);

        float factor = momentum;
        if (momentum < 0.0f) {
            factor = 1.0f / static_cast<float>(*num_batches);
        } else if (c == 0) {
            *num_batches += 1;
        }

        const float unbiased_var =
            count > 1
                ? variance * (static_cast<float>(count) /
                              static_cast<float>(count - 1))
                : variance;

        running_mean[c] =
            (1.0f - factor) * running_mean[c] + factor * mean;
        running_var[c] =
            (1.0f - factor) * running_var[c] + factor * unbiased_var;
    }
}

__global__ void batch_norm_apply_kernel(
    float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* stats,
    const float* residual,
    int64_t channels,
    int64_t spatial,
    int64_t count,
    float eps,
    bool training,
    bool apply_relu,
    bool add_residual) {
    const int64_t c = blockIdx.y;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kApplySize
                       + static_cast<int64_t>(threadIdx.x) * 4;

    float mean;
    float inv_std;
    if (training) {
        mean = stats[c * 2];
        inv_std = stats[c * 2 + 1];
    } else {
        mean = running_mean[c];
        inv_std = rsqrtf(running_var[c] + eps);
    }

    const float scale = weight[c];
    const float shift = bias[c];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t k = base + j;
        if (k < count) {
            const int64_t n = k / spatial;
            const int64_t s = k - n * spatial;
            const int64_t offset = n * channels * spatial + c * spatial + s;

            float value = (x[offset] - mean) * inv_std;
            value = value * scale + shift;
            if (add_residual) {
                value += residual[offset];
            }
            if (apply_relu) {
                value = value > 0.0f ? value : 0.0f;
            }
            x[offset] = value;
        }
    }
}

torch::Tensor batch_norm_inplace(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    torch::Tensor residual,
    bool training,
    double momentum,
    double eps,
    bool apply_relu,
    bool add_residual) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda() &&
                num_batches_tracked.is_cuda(),
                "BatchNorm parameters and buffers must be CUDA tensors");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t count = n * spatial;

    if (add_residual) {
        TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() &&
                    residual.sizes() == x.sizes(),
                    "residual must be contiguous and match input shape");
    }
    if (count == 0) {
        return x;
    }

    c10::cuda::CUDAGuard device_guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    float* stats_ptr = nullptr;
    torch::Tensor stats;
    int chunks = 0;

    if (training) {
        chunks = static_cast<int>((count + kPartialSize - 1) / kPartialSize);
        auto partials = torch::empty({channels, chunks, 2}, x.options());
        stats = torch::empty({channels, 2}, x.options());
        stats_ptr = stats.data_ptr<float>();

        if (momentum < 0.0) {
            bump_num_batches_kernel<<<1, 1, 0, stream>>>(
                num_batches_tracked.data_ptr<int64_t>());
        }

        batch_norm_partials_kernel<<<
            dim3(chunks, channels), kThreads, 0, stream>>>(
            x.data_ptr<float>(),
            partials.data_ptr<float>(),
            channels,
            spatial,
            count,
            chunks);

        batch_norm_finalize_kernel<<<channels, kThreads, 0, stream>>>(
            partials.data_ptr<float>(),
            stats_ptr,
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            channels,
            count,
            chunks,
            static_cast<float>(momentum),
            static_cast<float>(eps));
    }

    const int apply_chunks =
        static_cast<int>((count + kApplySize - 1) / kApplySize);
    batch_norm_apply_kernel<<<
        dim3(apply_chunks, channels), kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        stats_ptr,
        residual.data_ptr<float>(),
        channels,
        spatial,
        count,
        static_cast<float>(eps),
        training,
        apply_relu,
        add_residual);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x;
}
"""

_bn_ext = load_inline(
    name="resnet_custom_batch_norm_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["batch_norm_inplace"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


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

    @staticmethod
    def _batch_norm(x, bn, residual=None, relu=False):
        momentum = -1.0 if bn.momentum is None else float(bn.momentum)
        residual_arg = x if residual is None else residual
        return _bn_ext.batch_norm_inplace(
            x,
            bn.weight,
            bn.bias,
            bn.running_mean,
            bn.running_var,
            bn.num_batches_tracked,
            residual_arg,
            bn.training,
            momentum,
            float(bn.eps),
            relu,
            residual is not None,
        )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self._batch_norm(out, self.bn1, relu=True)

        out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample[0](x)
            identity = self._batch_norm(identity, self.downsample[1])

        out = self._batch_norm(out, self.bn2, residual=identity, relu=True)
        return out


def get_inputs():
    return [torch.rand(10, 3, 224, 224)]


def get_init_inputs():
    return [3, 64, 1]
