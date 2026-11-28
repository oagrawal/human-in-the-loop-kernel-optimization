import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor custom_batch_norm(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    bool cumulative_momentum,
    double momentum,
    double eps);

torch::Tensor residual_add_relu(
    torch::Tensor out,
    torch::Tensor identity);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int kThreads = 256;

__global__ void increment_batches_kernel(int64_t* num_batches_tracked) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *num_batches_tracked += 1;
    }
}

__global__ void batch_norm_stats_kernel(
    const float* input,
    float* mean,
    float* variance,
    float* running_mean,
    float* running_var,
    const int64_t* num_batches_tracked,
    int64_t channels,
    int64_t samples_per_channel,
    int64_t spatial_size,
    float momentum,
    bool cumulative_momentum) {
    const int64_t channel = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ double sums[kThreads];
    __shared__ double sum_squares[kThreads];

    double local_sum = 0.0;
    double local_sum_squares = 0.0;

    for (int64_t i = tid; i < samples_per_channel; i += blockDim.x) {
        const int64_t n = i / spatial_size;
        const int64_t s = i - n * spatial_size;
        const int64_t index = (n * channels + channel) * spatial_size + s;
        const double value = static_cast<double>(input[index]);
        local_sum += value;
        local_sum_squares += value * value;
    }

    sums[tid] = local_sum;
    sum_squares[tid] = local_sum_squares;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sums[tid] += sums[tid + offset];
            sum_squares[tid] += sum_squares[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double count = static_cast<double>(samples_per_channel);
        const double channel_mean = sums[0] / count;
        double channel_var = sum_squares[0] / count - channel_mean * channel_mean;
        channel_var = channel_var < 0.0 ? 0.0 : channel_var;

        mean[channel] = static_cast<float>(channel_mean);
        variance[channel] = static_cast<float>(channel_var);

        const double unbiased_var =
            channel_var * count / static_cast<double>(samples_per_channel - 1);
        const float factor = cumulative_momentum
            ? 1.0f / static_cast<float>(*num_batches_tracked)
            : momentum;

        running_mean[channel] =
            (1.0f - factor) * running_mean[channel] +
            factor * static_cast<float>(channel_mean);
        running_var[channel] =
            (1.0f - factor) * running_var[channel] +
            factor * static_cast<float>(unbiased_var);
    }
}

__global__ void batch_norm_apply_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* mean,
    const float* variance,
    int64_t total,
    int64_t channels,
    int64_t spatial_size,
    float eps) {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index < total) {
        const int64_t channel = (index / spatial_size) % channels;
        const float inv_std = rsqrtf(variance[channel] + eps);
        output[index] =
            (input[index] - mean[channel]) * inv_std * weight[channel] +
            bias[channel];
    }
}

__global__ void residual_add_relu_kernel(
    float* out,
    const float* identity,
    int64_t size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        const float value = out[idx] + identity[idx];
        out[idx] = value > 0.0f ? value : 0.0f;
    }
}

torch::Tensor custom_batch_norm(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    bool cumulative_momentum,
    double momentum,
    double eps) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(input.dim() == 4 && input.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda(),
                "BatchNorm parameters and buffers must be CUDA tensors");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t spatial_size = input.size(2) * input.size(3);
    const int64_t samples_per_channel = n * spatial_size;
    const int64_t total = input.numel();

    auto output = torch::empty_like(input);
    torch::Tensor mean;
    torch::Tensor variance;

    if (training) {
        TORCH_CHECK(samples_per_channel > 1,
                    "training BatchNorm requires more than one value per channel");
        TORCH_CHECK(num_batches_tracked.is_cuda(),
                    "num_batches_tracked must be a CUDA tensor");

        mean = torch::empty({channels}, input.options());
        variance = torch::empty({channels}, input.options());

        auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
        increment_batches_kernel<<<1, 1, 0, stream>>>(
            num_batches_tracked.data_ptr<int64_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        batch_norm_stats_kernel<<<
            static_cast<unsigned int>(channels), kThreads, 0, stream>>>(
            input.data_ptr<float>(),
            mean.data_ptr<float>(),
            variance.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            channels,
            samples_per_channel,
            spatial_size,
            static_cast<float>(momentum),
            cumulative_momentum);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        mean = running_mean;
        variance = running_var;
    }

    const int64_t blocks = (total + kThreads - 1) / kThreads;
    batch_norm_apply_kernel<<<
        static_cast<unsigned int>(blocks), kThreads, 0,
        at::cuda::getCurrentCUDAStream(input.get_device())>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        mean.data_ptr<float>(),
        variance.data_ptr<float>(),
        total,
        channels,
        spatial_size,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}

torch::Tensor residual_add_relu(torch::Tensor out, torch::Tensor identity) {
    TORCH_CHECK(out.is_cuda() && identity.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(out.scalar_type() == at::kFloat &&
                identity.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(out.sizes() == identity.sizes(),
                "input shapes must match");
    TORCH_CHECK(out.is_contiguous() && identity.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(out.device());
    const int64_t size = out.numel();
    if (size == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);
    residual_add_relu_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream(out.get_device())>>>(
        out.data_ptr<float>(), identity.data_ptr<float>(), size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="residual_bn_custom_ext",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["custom_batch_norm", "residual_add_relu"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _apply_custom_batch_norm(x, bn):
    return _ext.custom_batch_norm(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        bn.num_batches_tracked,
        bn.training,
        bn.momentum is None,
        0.1 if bn.momentum is None else bn.momentum,
        bn.eps,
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
                in_channels, out_channels * self.expansion, kernel_size=1,
                stride=stride, bias=False
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = _apply_custom_batch_norm(out, self.bn1)
        out = self.relu(out)

        out = self.conv2(out)
        out = _apply_custom_batch_norm(out, self.bn2)

        if self.downsample is not None:
            identity = self.downsample[0](x)
            identity = _apply_custom_batch_norm(identity, self.downsample[1])

        return _ext.residual_add_relu(out, identity)
