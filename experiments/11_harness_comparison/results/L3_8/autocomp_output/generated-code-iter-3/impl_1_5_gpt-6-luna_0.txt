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
    double momentum,
    double eps
);

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("batch_norm", &batch_norm_cuda, "Custom CUDA BatchNorm");
    m.def("fused_add_relu", &fused_add_relu_cuda, "Fused residual add and ReLU");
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
constexpr int64_t kChunk = 1024;

__device__ __forceinline__ float block_sum(float value, float* shared) {
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    return shared[0];
}

// The per-channel samples are laid out across batches in NCHW storage.
__device__ __forceinline__ int64_t nchw_offset(
    int64_t sample, int64_t channel, int64_t channels, int64_t spatial
) {
    return ((sample / spatial) * channels + channel) * spatial
           + (sample % spatial);
}

__global__ void partial_sum_kernel(
    const float* x, float* partial, int64_t channels, int64_t samples,
    int64_t spatial, int64_t parts
) {
    const int64_t channel = blockIdx.y;
    const int64_t part = blockIdx.x;
    const int64_t begin = part * kChunk;
    const int64_t end = min(begin + kChunk, samples);

    float sum = 0.0f;
    for (int64_t s = begin + threadIdx.x; s < end; s += blockDim.x) {
        sum += x[nchw_offset(s, channel, channels, spatial)];
    }

    __shared__ float shared[kThreads];
    const float total = block_sum(sum, shared);
    if (threadIdx.x == 0) {
        partial[channel * parts + part] = total;
    }
}

__global__ void finalize_mean_kernel(
    const float* partial, float* mean, int64_t channels, int64_t parts,
    int64_t samples
) {
    const int64_t channel = blockIdx.x;
    float sum = 0.0f;
    for (int64_t p = threadIdx.x; p < parts; p += blockDim.x) {
        sum += partial[channel * parts + p];
    }

    __shared__ float shared[kThreads];
    const float total = block_sum(sum, shared);
    if (threadIdx.x == 0) {
        mean[channel] = total / static_cast<float>(samples);
    }
}

__global__ void partial_var_kernel(
    const float* x, const float* mean, float* partial_var,
    int64_t channels, int64_t samples, int64_t spatial, int64_t parts
) {
    const int64_t channel = blockIdx.y;
    const int64_t part = blockIdx.x;
    const int64_t begin = part * kChunk;
    const int64_t end = min(begin + kChunk, samples);
    const float channel_mean = mean[channel];

    float sum = 0.0f;
    for (int64_t s = begin + threadIdx.x; s < end; s += blockDim.x) {
        const float d = x[nchw_offset(s, channel, channels, spatial)] - channel_mean;
        sum += d * d;
    }

    __shared__ float shared[kThreads];
    const float total = block_sum(sum, shared);
    if (threadIdx.x == 0) {
        partial_var[channel * parts + part] = total;
    }
}

__global__ void finalize_var_kernel(
    const float* partial_var, const float* mean, float* variance,
    float* running_mean, float* running_var, int64_t channels,
    int64_t parts, int64_t samples, float momentum, bool update_running
) {
    const int64_t channel = blockIdx.x;
    float sum = 0.0f;
    for (int64_t p = threadIdx.x; p < parts; p += blockDim.x) {
        sum += partial_var[channel * parts + p];
    }

    __shared__ float shared[kThreads];
    const float total = block_sum(sum, shared);
    if (threadIdx.x == 0) {
        const float var = total / static_cast<float>(samples);
        variance[channel] = var;

        if (update_running) {
            const float unbiased_var =
                var * (static_cast<float>(samples) /
                       static_cast<float>(samples - 1));
            running_mean[channel] =
                (1.0f - momentum) * running_mean[channel]
                + momentum * mean[channel];
            running_var[channel] =
                (1.0f - momentum) * running_var[channel]
                + momentum * unbiased_var;
        }
    }
}

__global__ void normalize_kernel(
    const float* x, const float* mean, const float* variance,
    const float* weight, const float* bias, float* out,
    int64_t total, int64_t channels, int64_t spatial, float eps
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x
                      + threadIdx.x;
    if (i < total) {
        const int64_t channel = (i / spatial) % channels;
        const float inv_std = rsqrtf(variance[channel] + eps);
        out[i] = (x[i] - mean[channel]) * inv_std * weight[channel]
                 + bias[channel];
    }
}

__global__ void fused_add_relu_kernel(
    const float* a, const float* b, float* out, int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

} // namespace

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    bool use_batch_stats,
    bool update_running_stats,
    double momentum,
    double eps
) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda(),
                "BatchNorm parameters and buffers must be CUDA tensors");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t c = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t samples = n * spatial;
    const int64_t total = x.numel();

    auto out = torch::empty_like(x);
    if (total == 0) {
        return out;
    }

    const float* mean_ptr;
    const float* var_ptr;
    torch::Tensor batch_mean;
    torch::Tensor batch_var;

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (use_batch_stats) {
        TORCH_CHECK(samples > 1, "Expected more than 1 value per channel in training");
        const int64_t parts = (samples + kChunk - 1) / kChunk;
        auto partial = torch::empty({c, parts}, x.options());
        batch_mean = torch::empty({c}, x.options());
        batch_var = torch::empty({c}, x.options());
        auto partial_var = torch::empty({c, parts}, x.options());

        const dim3 partial_grid(static_cast<unsigned int>(parts),
                                static_cast<unsigned int>(c));
        partial_sum_kernel<<<partial_grid, kThreads, 0, stream>>>(
            x.data_ptr<float>(), partial.data_ptr<float>(), c, samples,
            spatial, parts);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        finalize_mean_kernel<<<static_cast<unsigned int>(c), kThreads, 0, stream>>>(
            partial.data_ptr<float>(), batch_mean.data_ptr<float>(),
            c, parts, samples);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        partial_var_kernel<<<partial_grid, kThreads, 0, stream>>>(
            x.data_ptr<float>(), batch_mean.data_ptr<float>(),
            partial_var.data_ptr<float>(), c, samples, spatial, parts);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        finalize_var_kernel<<<static_cast<unsigned int>(c), kThreads, 0, stream>>>(
            partial_var.data_ptr<float>(), batch_mean.data_ptr<float>(),
            batch_var.data_ptr<float>(), running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(), c, parts, samples,
            static_cast<float>(momentum), update_running_stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        mean_ptr = batch_mean.data_ptr<float>();
        var_ptr = batch_var.data_ptr<float>();
    } else {
        mean_ptr = running_mean.data_ptr<float>();
        var_ptr = running_var.data_ptr<float>();
    }

    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    normalize_kernel<<<blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(), mean_ptr, var_ptr, weight.data_ptr<float>(),
        bias.data_ptr<float>(), out.data_ptr<float>(), total, c, spatial,
        static_cast<float>(eps));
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
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(a.get_device())
        >>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="custom_resnet_batch_norm_and_add_relu",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


def _custom_batch_norm(x, bn):
    use_batch_stats = bn.training or not bn.track_running_stats
    update_running_stats = bn.training and bn.track_running_stats

    momentum = bn.momentum if bn.momentum is not None else 0.0
    if update_running_stats:
        bn.num_batches_tracked.add_(1)
        if bn.momentum is None:
            momentum = 1.0 / float(bn.num_batches_tracked.item())

    return _get_ext().batch_norm(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        use_batch_stats,
        update_running_stats,
        float(momentum),
        float(bn.eps),
    )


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
        identity = _custom_batch_norm(self.downsample[0](x), self.downsample[1])

        out = self.relu(_custom_batch_norm(self.conv1(x), self.bn1))
        out = _custom_batch_norm(self.conv2(out), self.bn2)

        return _get_ext().fused_add_relu(out, identity)
