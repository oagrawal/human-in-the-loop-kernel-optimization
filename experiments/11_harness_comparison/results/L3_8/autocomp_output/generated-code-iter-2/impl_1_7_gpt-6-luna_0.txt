import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor residual,
    bool use_batch_stats,
    bool update_running_stats,
    bool apply_relu,
    double momentum,
    double eps);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int kThreads = 256;
constexpr int kChunk = 1024;

__global__ void partial_stats_kernel(
    const float* x,
    double* partials,
    int64_t m,
    int chunks) {
    const int c = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t start = static_cast<int64_t>(chunk) * kChunk;
    const int64_t candidate_end = start + kChunk;
    const int64_t end = candidate_end < m ? candidate_end : m;
    const int64_t base = static_cast<int64_t>(c) * m;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (int64_t i = start + tid; i < end; i += blockDim.x) {
        const double v = static_cast<double>(x[base + i]);
        sum += v;
        sum_sq += v * v;
    }

    __shared__ double sums[kThreads];
    __shared__ double sums_sq[kThreads];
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
        const int64_t offset =
            (static_cast<int64_t>(c) * chunks + chunk) * 2;
        partials[offset] = sums[0];
        partials[offset + 1] = sums_sq[0];
    }
}

__global__ void finalize_stats_kernel(
    const double* partials,
    float* means,
    float* inv_stds,
    float* running_mean,
    float* running_var,
    int channels,
    int chunks,
    int64_t m,
    float eps,
    float momentum,
    bool update_running_stats) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    double sum = 0.0;
    double sum_sq = 0.0;
    for (int p = tid; p < chunks; p += blockDim.x) {
        const int64_t offset =
            (static_cast<int64_t>(c) * chunks + p) * 2;
        sum += partials[offset];
        sum_sq += partials[offset + 1];
    }

    __shared__ double sums[kThreads];
    __shared__ double sums_sq[kThreads];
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
        const double mean = sums[0] / static_cast<double>(m);
        double var = sums_sq[0] / static_cast<double>(m) - mean * mean;
        var = var > 0.0 ? var : 0.0;

        means[c] = static_cast<float>(mean);
        inv_stds[c] = rsqrtf(static_cast<float>(var) + eps);

        if (update_running_stats) {
            const double unbiased_var =
                (m > 1) ? var * static_cast<double>(m) /
                              static_cast<double>(m - 1)
                        : var;
            running_mean[c] =
                (1.0f - momentum) * running_mean[c] +
                momentum * static_cast<float>(mean);
            running_var[c] =
                (1.0f - momentum) * running_var[c] +
                momentum * static_cast<float>(unbiased_var);
        }
    }
}

__global__ void inference_stats_kernel(
    const float* running_mean,
    const float* running_var,
    float* means,
    float* inv_stds,
    int channels,
    float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        means[c] = running_mean[c];
        inv_stds[c] = rsqrtf(running_var[c] + eps);
    }
}

__global__ void normalize_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* residual,
    const float* means,
    const float* inv_stds,
    float* out,
    int64_t total,
    int64_t m,
    int channels,
    bool has_weight,
    bool has_bias,
    bool has_residual,
    bool apply_relu) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int c = static_cast<int>((idx / m) % channels);
    const float gamma = has_weight ? weight[c] : 1.0f;
    const float beta = has_bias ? bias[c] : 0.0f;

    float value = (x[idx] - means[c]) * inv_stds[c];
    value = value * gamma + beta;

    if (has_residual) {
        value += residual[idx];
    }
    if (apply_relu && value < 0.0f) {
        value = 0.0f;
    }
    out[idx] = value;
}

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor residual,
    bool use_batch_stats,
    bool update_running_stats,
    bool apply_relu,
    double momentum,
    double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda(),
                "affine parameters must be CUDA tensors");

    const int channels = static_cast<int>(x.size(1));
    const int64_t m = x.size(0) * x.size(2) * x.size(3);
    const int64_t total = x.numel();
    TORCH_CHECK(m > 0, "batch-normalization input must not be empty");

    const bool has_weight = weight.numel() != 0;
    const bool has_bias = bias.numel() != 0;
    const bool has_residual = residual.numel() != 0;

    if (has_residual) {
        TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() &&
                    residual.sizes() == x.sizes(),
                    "residual must be contiguous and match the input shape");
    }

    auto out = torch::empty_like(x);
    auto means = torch::empty({channels}, x.options());
    auto inv_stds = torch::empty({channels}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    if (use_batch_stats) {
        TORCH_CHECK(m > 1, "batch norm requires more than one value per channel");
        const int chunks = static_cast<int>((m + kChunk - 1) / kChunk);
        auto partials = torch::empty(
            {channels, chunks, 2},
            x.options().dtype(torch::kFloat64));

        partial_stats_kernel<<<dim3(channels, chunks), kThreads, 0, stream>>>(
            x.data_ptr<float>(),
            partials.data_ptr<double>(),
            m,
            chunks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        finalize_stats_kernel<<<channels, kThreads, 0, stream>>>(
            partials.data_ptr<double>(),
            means.data_ptr<float>(),
            inv_stds.data_ptr<float>(),
            update_running_stats ? running_mean.data_ptr<float>() : nullptr,
            update_running_stats ? running_var.data_ptr<float>() : nullptr,
            channels,
            chunks,
            m,
            static_cast<float>(eps),
            static_cast<float>(momentum),
            update_running_stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        TORCH_CHECK(running_mean.numel() == channels &&
                    running_var.numel() == channels,
                    "running statistics are required for inference");
        inference_stats_kernel<<<(channels + kThreads - 1) / kThreads,
                                 kThreads, 0, stream>>>(
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            means.data_ptr<float>(),
            inv_stds.data_ptr<float>(),
            channels,
            static_cast<float>(eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int output_blocks =
        static_cast<int>((total + kThreads - 1) / kThreads);
    normalize_kernel<<<output_blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        has_weight ? weight.data_ptr<float>() : nullptr,
        has_bias ? bias.data_ptr<float>() : nullptr,
        has_residual ? residual.data_ptr<float>() : nullptr,
        means.data_ptr<float>(),
        inv_stds.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        m,
        channels,
        has_weight,
        has_bias,
        has_residual,
        apply_relu);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_bn_ext = load_inline(
    name="residual_block_batch_norm_cuda_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["batch_norm_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _empty_like_on_device(x):
    return torch.empty((0,), device=x.device, dtype=x.dtype)


def _batch_norm_cuda(x, bn, residual=None, apply_relu=False):
    use_batch_stats = bn.training or bn.running_mean is None
    update_running_stats = bn.training and bn.track_running_stats

    if update_running_stats:
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)

    if bn.momentum is None:
        momentum = 1.0 / int(bn.num_batches_tracked.item())
    else:
        momentum = float(bn.momentum)

    weight = bn.weight if bn.weight is not None else _empty_like_on_device(x)
    bias = bn.bias if bn.bias is not None else _empty_like_on_device(x)
    running_mean = (
        bn.running_mean if bn.running_mean is not None else _empty_like_on_device(x)
    )
    running_var = (
        bn.running_var if bn.running_var is not None else _empty_like_on_device(x)
    )
    residual_arg = residual if residual is not None else _empty_like_on_device(x)

    return _bn_ext.batch_norm_cuda(
        x,
        weight,
        bias,
        running_mean,
        running_var,
        residual_arg,
        use_batch_stats,
        update_running_stats,
        apply_relu,
        momentum,
        float(bn.eps),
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
        out = _batch_norm_cuda(out, self.bn1, apply_relu=True)

        out = self.conv2(out)
        identity = self.downsample[0](x)
        identity = _batch_norm_cuda(identity, self.downsample[1])

        return _batch_norm_cuda(
            out, self.bn2, residual=identity, apply_relu=True
        )
