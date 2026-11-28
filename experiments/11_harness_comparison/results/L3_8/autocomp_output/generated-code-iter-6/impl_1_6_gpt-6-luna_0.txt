import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor bn_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    double eps,
    double momentum,
    bool training);

torch::Tensor bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor weight_a,
    torch::Tensor bias_a,
    torch::Tensor running_mean_a,
    torch::Tensor running_var_a,
    torch::Tensor num_batches_tracked_a,
    double eps_a,
    double momentum_a,
    bool training_a,
    torch::Tensor b,
    torch::Tensor weight_b,
    torch::Tensor bias_b,
    torch::Tensor running_mean_b,
    torch::Tensor running_var_b,
    torch::Tensor num_batches_tracked_b,
    double eps_b,
    double momentum_b,
    bool training_b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bn_relu", &bn_relu_cuda, "Batch normalization fused with ReLU");
    m.def("bn_add_relu", &bn_add_relu_cuda,
          "Two batch normalizations fused with residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int64_t kChunkSize = 4096;

__global__ void increment_counter_kernel(int64_t* counter) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ++(*counter);
    }
}

// Each block computes partial sum and sum-of-squares for one channel/chunk.
__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial,
    int64_t n,
    int channels,
    int64_t spatial,
    int chunks) {
    const int c = blockIdx.y;
    const int chunk = blockIdx.x;
    const int64_t start = static_cast<int64_t>(chunk) * kChunkSize;
    const int64_t end = min(start + kChunkSize, n);

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t j = start + threadIdx.x; j < end; j += blockDim.x) {
        const int64_t batch = j / spatial;
        const int64_t pos = j - batch * spatial;
        const int64_t offset =
            (batch * static_cast<int64_t>(channels) + c) * spatial + pos;
        const float value = x[offset];
        sum += value;
        sum_sq += value * value;
    }

    __shared__ float sums[kThreads];
    __shared__ float squares[kThreads];
    sums[threadIdx.x] = sum;
    squares[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            squares[threadIdx.x] += squares[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t index = static_cast<int64_t>(c) * chunks + chunk;
        partial[index] = sums[0];
        partial[static_cast<int64_t>(channels) * chunks + index] = squares[0];
    }
}

// Finalize per-channel statistics and update running statistics in training.
__global__ void finalize_stats_kernel(
    const float* __restrict__ partial,
    float* __restrict__ stats,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    const int64_t* __restrict__ num_batches_tracked,
    int channels,
    int chunks,
    int64_t n,
    float eps,
    float momentum) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int64_t index = static_cast<int64_t>(c) * chunks + chunk;
        sum += partial[index];
        sum_sq += partial[static_cast<int64_t>(channels) * chunks + index];
    }

    const float mean = sum / static_cast<float>(n);
    float variance = sum_sq / static_cast<float>(n) - mean * mean;
    variance = variance < 0.0f ? 0.0f : variance;

    stats[c] = mean;
    stats[channels + c] = rsqrtf(variance + eps);

    float factor = momentum;
    if (factor < 0.0f) {
        factor = 1.0f / static_cast<float>(*num_batches_tracked);
    }

    const float unbiased_var =
        variance * (static_cast<float>(n) / static_cast<float>(n - 1));
    running_mean[c] = (1.0f - factor) * running_mean[c] + factor * mean;
    running_var[c] = (1.0f - factor) * running_var[c] + factor * unbiased_var;
}

__global__ void eval_stats_kernel(
    float* __restrict__ stats,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    int channels,
    float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        stats[c] = running_mean[c];
        stats[channels + c] = rsqrtf(running_var[c] + eps);
    }
}

__global__ void bn_relu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ stats,
    float* __restrict__ out,
    int64_t total,
    int channels,
    int64_t spatial) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const int c = static_cast<int>((i / spatial) % channels);
        const float mean = stats[c];
        const float inv_std = stats[channels + c];
        const float value = ((x[i] - mean) * inv_std) * weight[c] + bias[c];
        out[i] = value < 0.0f ? 0.0f : value;
    }
}

__global__ void bn_add_relu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ weight_a,
    const float* __restrict__ bias_a,
    const float* __restrict__ stats_a,
    const float* __restrict__ b,
    const float* __restrict__ weight_b,
    const float* __restrict__ bias_b,
    const float* __restrict__ stats_b,
    float* __restrict__ out,
    int64_t total,
    int channels,
    int64_t spatial) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        const int c = static_cast<int>((i / spatial) % channels);

        const float value_a =
            ((a[i] - stats_a[c]) * stats_a[channels + c]) * weight_a[c] + bias_a[c];
        const float value_b =
            ((b[i] - stats_b[c]) * stats_b[channels + c]) * weight_b[c] + bias_b[c];

        const float value = value_a + value_b;
        out[i] = value < 0.0f ? 0.0f : value;
    }
}

torch::Tensor compute_stats(
    const torch::Tensor& x,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    float eps,
    float momentum,
    bool training) {
    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t n = x.size(0) * spatial;
    auto stats = torch::empty({2LL * channels}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (training) {
        TORCH_CHECK(n > 1, "Expected more than 1 value per channel when training");

        increment_counter_kernel<<<1, 1, 0, stream>>>(
            num_batches_tracked.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int chunks = static_cast<int>((n + kChunkSize - 1) / kChunkSize);
        auto partial = torch::empty(
            {2LL * channels * chunks}, x.options());

        partial_stats_kernel<<<dim3(chunks, channels), kThreads, 0, stream>>>(
            x.data_ptr<float>(),
            partial.data_ptr<float>(),
            n,
            channels,
            spatial,
            chunks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        finalize_stats_kernel<<<
            (channels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            partial.data_ptr<float>(),
            stats.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            channels,
            chunks,
            n,
            eps,
            momentum);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        eval_stats_kernel<<<
            (channels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            stats.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            channels,
            eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return stats;
}

void check_bn_input(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    const torch::Tensor& running_mean,
    const torch::Tensor& running_var,
    const torch::Tensor& num_batches_tracked) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(x.is_contiguous() && x.dim() == 4,
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda() &&
                num_batches_tracked.is_cuda(),
                "batch-normalization tensors must be CUDA tensors");
}

} // namespace

torch::Tensor bn_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    double eps,
    double momentum,
    bool training) {
    check_bn_input(x, weight, bias, running_mean, running_var, num_batches_tracked);
    c10::cuda::CUDAGuard device_guard(x.device());

    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t total = x.numel();
    auto stats = compute_stats(
        x, running_mean, running_var, num_batches_tracked,
        static_cast<float>(eps), static_cast<float>(momentum), training);
    auto out = torch::empty(x.sizes(), x.options());

    bn_relu_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1) / kThreads),
        kThreads,
        0,
        at::cuda::getCurrentCUDAStream(x.get_device())>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        stats.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor bn_add_relu_cuda(
    torch::Tensor a,
    torch::Tensor weight_a,
    torch::Tensor bias_a,
    torch::Tensor running_mean_a,
    torch::Tensor running_var_a,
    torch::Tensor num_batches_tracked_a,
    double eps_a,
    double momentum_a,
    bool training_a,
    torch::Tensor b,
    torch::Tensor weight_b,
    torch::Tensor bias_b,
    torch::Tensor running_mean_b,
    torch::Tensor running_var_b,
    torch::Tensor num_batches_tracked_b,
    double eps_b,
    double momentum_b,
    bool training_b) {
    check_bn_input(a, weight_a, bias_a, running_mean_a, running_var_a, num_batches_tracked_a);
    check_bn_input(b, weight_b, bias_b, running_mean_b, running_var_b, num_batches_tracked_b);
    TORCH_CHECK(a.sizes() == b.sizes(), "residual inputs must have matching shapes");

    c10::cuda::CUDAGuard device_guard(a.device());

    const int channels = static_cast<int>(a.size(1));
    const int64_t spatial = a.size(2) * a.size(3);
    const int64_t total = a.numel();

    auto stats_a = compute_stats(
        a, running_mean_a, running_var_a, num_batches_tracked_a,
        static_cast<float>(eps_a), static_cast<float>(momentum_a), training_a);
    auto stats_b = compute_stats(
        b, running_mean_b, running_var_b, num_batches_tracked_b,
        static_cast<float>(eps_b), static_cast<float>(momentum_b), training_b);

    auto out = torch::empty(a.sizes(), a.options());
    bn_add_relu_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1) / kThreads),
        kThreads,
        0,
        at::cuda::getCurrentCUDAStream(a.get_device())>>>(
        a.data_ptr<float>(),
        weight_a.data_ptr<float>(),
        bias_a.data_ptr<float>(),
        stats_a.data_ptr<float>(),
        b.data_ptr<float>(),
        weight_b.data_ptr<float>(),
        bias_b.data_ptr<float>(),
        stats_b.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_bn_ext = None


def _get_bn_ext():
    global _bn_ext
    if _bn_ext is None:
        _bn_ext = load_inline(
            name="resnet_custom_batch_norm_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            with_cuda=True,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _bn_ext


def _momentum_value(bn):
    return -1.0 if bn.momentum is None else float(bn.momentum)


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
        ext = _get_bn_ext()

        identity = self.downsample[0](x)

        out = self.conv1(x)
        bn1 = self.bn1
        out = ext.bn_relu(
            out,
            bn1.weight,
            bn1.bias,
            bn1.running_mean,
            bn1.running_var,
            bn1.num_batches_tracked,
            bn1.eps,
            _momentum_value(bn1),
            bn1.training,
        )

        out = self.conv2(out)

        bn2 = self.bn2
        projection_bn = self.downsample[1]
        return ext.bn_add_relu(
            out,
            bn2.weight,
            bn2.bias,
            bn2.running_mean,
            bn2.running_var,
            bn2.num_batches_tracked,
            bn2.eps,
            _momentum_value(bn2),
            bn2.training,
            identity,
            projection_bn.weight,
            projection_bn.bias,
            projection_bn.running_mean,
            projection_bn.running_var,
            projection_bn.num_batches_tracked,
            projection_bn.eps,
            _momentum_value(projection_bn),
            projection_bn.training,
        )
