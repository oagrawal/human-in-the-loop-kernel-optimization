import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    bool use_batch_stats,
    bool update_running_stats,
    float momentum,
    float eps,
    bool relu
);

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_norm", &batch_norm_cuda, "CUDA batch norm");
    m.def("fused_add_relu", &fused_add_relu_cuda, "Fused residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    int samples_per_channel,
    int spatial_size,
    int chunks,
    int channels
) {
    const int chunk = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int begin = chunk * 1024;
    const int end = min(begin + 1024, samples_per_channel);

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int p = begin + tid; p < end; p += blockDim.x) {
        const int n = p / spatial_size;
        const int s = p - n * spatial_size;
        const int offset = (n * channels + c) * spatial_size + s;
        const float value = x[offset];
        sum += value;
        sq_sum += value * value;
    }

    __shared__ float sums[256];
    __shared__ float sq_sums[256];
    sums[tid] = sum;
    sq_sums[tid] = sq_sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sq_sums[tid] += sq_sums[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int index = c * chunks + chunk;
        partial_sum[index] = sums[0];
        partial_sq_sum[index] = sq_sums[0];
    }
}

__global__ void finalize_stats_kernel(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq_sum,
    float* __restrict__ stats,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int chunks,
    int samples_per_channel,
    int channels,
    bool update_running_stats,
    float momentum,
    float eps
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int k = tid; k < chunks; k += blockDim.x) {
        const int index = c * chunks + k;
        sum += partial_sum[index];
        sq_sum += partial_sq_sum[index];
    }

    __shared__ float sums[256];
    __shared__ float sq_sums[256];
    sums[tid] = sum;
    sq_sums[tid] = sq_sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sq_sums[tid] += sq_sums[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float mean = sums[0] / samples_per_channel;
        const float variance = fmaxf(
            sq_sums[0] / samples_per_channel - mean * mean,
            0.0f
        );

        stats[2 * c] = mean;
        stats[2 * c + 1] = rsqrtf(variance + eps);

        if (update_running_stats) {
            const float unbiased_variance =
                samples_per_channel > 1
                    ? variance * (float(samples_per_channel) /
                                  float(samples_per_channel - 1))
                    : variance;
            running_mean[c] =
                (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] =
                (1.0f - momentum) * running_var[c] +
                momentum * unbiased_variance;
        }
    }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    const float* __restrict__ stats,
    float* __restrict__ out,
    int channels,
    int samples_per_channel,
    int spatial_size,
    bool use_batch_stats,
    float eps,
    bool relu
) {
    const int tile = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    if (tid == 0) {
        if (use_batch_stats) {
            mean_shared = stats[2 * c];
            inv_std_shared = stats[2 * c + 1];
        } else {
            mean_shared = running_mean[c];
            inv_std_shared = rsqrtf(running_var[c] + eps);
        }
    }
    __syncthreads();

    const int p = tile * blockDim.x + tid;
    if (p < samples_per_channel) {
        const int n = p / spatial_size;
        const int s = p - n * spatial_size;
        const int offset = (n * channels + c) * spatial_size + s;

        float value = (x[offset] - mean_shared) * inv_std_shared;
        value = value * weight[c] + bias[c];
        if (relu && value < 0.0f) {
            value = 0.0f;
        }
        out[offset] = value;
    }
}

__global__ void fused_add_relu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t n
) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    bool use_batch_stats,
    bool update_running_stats,
    float momentum,
    float eps,
    bool relu
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "x must be CUDA float32");
    TORCH_CHECK(x.is_contiguous() && x.dim() == 4,
                "x must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda(),
                "affine parameters must be CUDA tensors");
    TORCH_CHECK(running_mean.is_cuda() && running_var.is_cuda(),
                "running statistics must be CUDA tensors");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int channels = static_cast<int>(x.size(1));
    const int spatial_size = static_cast<int>(x.size(2) * x.size(3));
    const int samples = static_cast<int>(x.size(0)) * spatial_size;
    auto out = torch::empty_like(x);

    if (samples == 0) {
        return out;
    }

    constexpr int threads = 256;
    constexpr int partial_chunk = 1024;
    const int chunks = (samples + partial_chunk - 1) / partial_chunk;
    torch::Tensor stats;

    if (use_batch_stats) {
        auto partial_sum = torch::empty({channels, chunks}, x.options());
        auto partial_sq_sum = torch::empty({channels, chunks}, x.options());
        stats = torch::empty({channels, 2}, x.options());

        partial_stats_kernel<<<
            dim3(chunks, channels),
            threads,
            0,
            at::cuda::getCurrentCUDAStream(x.get_device())
        >>>(
            x.data_ptr<float>(),
            partial_sum.data_ptr<float>(),
            partial_sq_sum.data_ptr<float>(),
            samples,
            spatial_size,
            chunks,
            channels
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        finalize_stats_kernel<<<
            channels,
            threads,
            0,
            at::cuda::getCurrentCUDAStream(x.get_device())
        >>>(
            partial_sum.data_ptr<float>(),
            partial_sq_sum.data_ptr<float>(),
            stats.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            chunks,
            samples,
            channels,
            update_running_stats,
            momentum,
            eps
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int tiles = (samples + threads - 1) / threads;
    normalize_kernel<<<
        dim3(tiles, channels),
        threads,
        0,
        at::cuda::getCurrentCUDAStream(x.get_device())
    >>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        use_batch_stats ? stats.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        channels,
        samples,
        spatial_size,
        use_batch_stats,
        eps,
        relu
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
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
            blocks,
            threads,
            0,
            at::cuda::getCurrentCUDAStream(a.get_device())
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
            name="residual_add_relu_custom_batch_norm",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


def _custom_batch_norm(x, bn, relu=False):
    if not bn.track_running_stats or not bn.affine:
        raise RuntimeError(
            "This implementation requires affine BatchNorm with running statistics"
        )

    use_batch_stats = bn.training
    update_running_stats = bn.training and bn.track_running_stats
    momentum = 0.0 if bn.momentum is None else float(bn.momentum)

    if update_running_stats:
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)
        if bn.momentum is None:
            momentum = 1.0 / float(bn.num_batches_tracked.item())

    return _get_fused_ext().batch_norm(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        use_batch_stats,
        update_running_stats,
        momentum,
        float(bn.eps),
        relu,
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
        identity = self.downsample[0](x)
        identity = _custom_batch_norm(identity, self.downsample[1])

        out = self.conv1(x)
        out = _custom_batch_norm(out, self.bn1, relu=True)
        out = self.conv2(out)
        out = _custom_batch_norm(out, self.bn2)

        return _get_fused_ext().fused_add_relu(out, identity)
