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
    double eps,
    double momentum,
    bool training,
    bool apply_relu);

torch::Tensor residual_add_relu(
    torch::Tensor out,
    torch::Tensor identity);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int BN_THREADS = 256;
constexpr int BN_CHUNK = 4096;

// Reduces one channel across batch and spatial dimensions. NCHW channel
// elements are not contiguous across batches, so each flattened sample index
// is mapped back to its batch and spatial coordinates.
__global__ void bn_partial_stats_kernel(
    const float* __restrict__ input,
    float* __restrict__ partials,
    int64_t samples_per_channel,
    int64_t spatial,
    int channels,
    int chunks) {
    const int chunk = blockIdx.x;
    const int channel = blockIdx.y;
    const int64_t begin = static_cast<int64_t>(chunk) * BN_CHUNK;
    const int64_t end =
        begin + BN_CHUNK < samples_per_channel
            ? begin + BN_CHUNK
            : samples_per_channel;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t j = begin + threadIdx.x; j < end; j += blockDim.x) {
        const int64_t batch = j / spatial;
        const int64_t position = j - batch * spatial;
        const int64_t offset =
            (batch * channels + channel) * spatial + position;
        const float value = input[offset];
        sum += value;
        sum_sq += value * value;
    }

    __shared__ float sums[BN_THREADS];
    __shared__ float sums_sq[BN_THREADS];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = BN_THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t offset =
            (static_cast<int64_t>(channel) * chunks + chunk) * 2;
        partials[offset] = sums[0];
        partials[offset + 1] = sums_sq[0];
    }
}

__global__ void bn_finish_stats_kernel(
    const float* __restrict__ partials,
    float* __restrict__ mean,
    float* __restrict__ variance,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int64_t samples_per_channel,
    int chunks,
    float momentum) {
    const int channel = blockIdx.x;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < chunks; i += blockDim.x) {
        const int64_t offset =
            (static_cast<int64_t>(channel) * chunks + i) * 2;
        sum += partials[offset];
        sum_sq += partials[offset + 1];
    }

    __shared__ float sums[128];
    __shared__ float sums_sq[128];
    sums[threadIdx.x] = sum;
    sums_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float count = static_cast<float>(samples_per_channel);
        const float channel_mean = sums[0] / count;
        const float channel_var =
            fmaxf(sums_sq[0] / count - channel_mean * channel_mean, 0.0f);

        mean[channel] = channel_mean;
        variance[channel] = channel_var;

        const float unbiased_var =
            samples_per_channel > 1
                ? channel_var * count / (count - 1.0f)
                : channel_var;
        running_mean[channel] =
            (1.0f - momentum) * running_mean[channel] +
            momentum * channel_mean;
        running_var[channel] =
            (1.0f - momentum) * running_var[channel] +
            momentum * unbiased_var;
    }
}

__global__ void bn_apply_kernel(
    float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ mean,
    const float* __restrict__ variance,
    int64_t total_elements,
    int64_t spatial,
    int channels,
    float eps,
    bool apply_relu) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }

    const int channel = static_cast<int>((idx / spatial) % channels);
    float value =
        (input[idx] - mean[channel]) *
        rsqrtf(variance[channel] + eps) *
        weight[channel] + bias[channel];

    if (apply_relu) {
        value = value > 0.0f ? value : 0.0f;
    }
    input[idx] = value;
}

torch::Tensor batch_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double eps,
    double momentum,
    bool training,
    bool apply_relu) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must be a 4D tensor");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int64_t spatial = input.size(2) * input.size(3);
    const int64_t total_elements = input.numel();
    if (total_elements == 0) {
        return input;
    }

    const int64_t samples_per_channel =
        static_cast<int64_t>(batch) * spatial;
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const float* mean_ptr = running_mean.data_ptr<float>();
    const float* variance_ptr = running_var.data_ptr<float>();
    torch::Tensor mean;
    torch::Tensor variance;

    if (training) {
        const int chunks = static_cast<int>(
            (samples_per_channel + BN_CHUNK - 1) / BN_CHUNK);
        auto partials = torch::empty(
            {channels, chunks, 2}, input.options());
        mean = torch::empty({channels}, input.options());
        variance = torch::empty({channels}, input.options());

        bn_partial_stats_kernel<<<dim3(chunks, channels), BN_THREADS, 0, stream>>>(
            input.data_ptr<float>(),
            partials.data_ptr<float>(),
            samples_per_channel,
            spatial,
            channels,
            chunks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        bn_finish_stats_kernel<<<channels, 128, 0, stream>>>(
            partials.data_ptr<float>(),
            mean.data_ptr<float>(),
            variance.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            samples_per_channel,
            chunks,
            static_cast<float>(momentum));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        mean_ptr = mean.data_ptr<float>();
        variance_ptr = variance.data_ptr<float>();
    }

    const int blocks = static_cast<int>(
        (total_elements + BN_THREADS - 1) / BN_THREADS);
    bn_apply_kernel<<<blocks, BN_THREADS, 0, stream>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        mean_ptr,
        variance_ptr,
        total_elements,
        spatial,
        channels,
        static_cast<float>(eps),
        apply_relu);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return input;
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

torch::Tensor residual_add_relu(
    torch::Tensor out,
    torch::Tensor identity) {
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
        out.data_ptr<float>(),
        identity.data_ptr<float>(),
        size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_bn_ext = load_inline(
    name="residual_bn_inline_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["batch_norm_cuda", "residual_add_relu"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _custom_bn(x, bn, apply_relu=False):
    training = bool(bn.training)

    if training:
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)
            batches_tracked = int(bn.num_batches_tracked.item())

        if bn.momentum is None:
            momentum = 1.0 / batches_tracked
        else:
            momentum = float(bn.momentum)
    else:
        momentum = 0.0

    return _bn_ext.batch_norm_cuda(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        float(bn.eps),
        float(momentum),
        training,
        bool(apply_relu),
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

    def forward(self, x):
        out = self.conv1(x)
        out = _custom_bn(out, self.bn1, apply_relu=True)

        out = self.conv2(out)
        out = _custom_bn(out, self.bn2)

        identity = self.downsample[0](x)
        identity = _custom_bn(identity, self.downsample[1])

        return _bn_ext.residual_add_relu(out, identity)


def get_inputs():
    return [torch.rand(10, 3, 224, 224)]


def get_init_inputs():
    return [3, 64, 1]
