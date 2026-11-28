import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    double eps,
    double momentum
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_relu", &fused_add_relu_cuda, "Fused residual add and ReLU");
    m.def("batch_norm", &batch_norm_cuda, "CUDA batch normalization");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

constexpr int kThreads = 256;
constexpr int64_t kChunk = 2048;

__global__ void fused_add_relu_kernel(
    const float* a, const float* b, float* out, int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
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
        const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
        fused_add_relu_kernel<<<
            blocks, kThreads, 0, at::cuda::getCurrentCUDAStream(a.get_device())
        >>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// Welford partial statistics for one channel and one reduction chunk.
__global__ void batch_norm_partial_kernel(
    const float* x,
    double* partial,
    int64_t* num_batches_tracked,
    int64_t m,
    int64_t spatial,
    int channels
) {
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const int64_t begin = static_cast<int64_t>(p) * kChunk;
    const int64_t end = (begin + kChunk < m) ? begin + kChunk : m;

    double mean = 0.0;
    double m2 = 0.0;
    int count = 0;

    for (int64_t j = begin + threadIdx.x; j < end; j += blockDim.x) {
        const int64_t offset =
            (j / spatial) * static_cast<int64_t>(channels) * spatial
            + static_cast<int64_t>(c) * spatial
            + (j % spatial);
        const double value = static_cast<double>(x[offset]);
        ++count;
        const double delta = value - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (value - mean);
    }

    __shared__ double means[kThreads];
    __shared__ double m2s[kThreads];
    __shared__ int counts[kThreads];

    means[threadIdx.x] = mean;
    m2s[threadIdx.x] = m2;
    counts[threadIdx.x] = count;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const int na = counts[threadIdx.x];
            const int nb = counts[threadIdx.x + stride];
            if (nb > 0) {
                if (na == 0) {
                    means[threadIdx.x] = means[threadIdx.x + stride];
                    m2s[threadIdx.x] = m2s[threadIdx.x + stride];
                    counts[threadIdx.x] = nb;
                } else {
                    const double delta =
                        means[threadIdx.x + stride] - means[threadIdx.x];
                    const int total = na + nb;
                    means[threadIdx.x] += delta * static_cast<double>(nb) / total;
                    m2s[threadIdx.x] += m2s[threadIdx.x + stride]
                        + delta * delta * static_cast<double>(na) * nb / total;
                    counts[threadIdx.x] = total;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t index = (static_cast<int64_t>(c) * gridDim.y + p) * 2;
        partial[index] = means[0];
        partial[index + 1] = m2s[0];

        // Increment once per training forward. The following kernel runs later
        // on the same stream and can safely use the updated counter.
        if (c == 0 && p == 0) {
            num_batches_tracked[0] += 1;
        }
    }
}

__global__ void batch_norm_finalize_kernel(
    const double* partial,
    float* mean,
    float* var,
    float* running_mean,
    float* running_var,
    const int64_t* num_batches_tracked,
    int64_t m,
    int parts,
    float momentum
) {
    const int c = blockIdx.x;
    double local_mean = 0.0;
    double local_m2 = 0.0;
    int64_t local_count = 0;

    for (int p = threadIdx.x; p < parts; p += blockDim.x) {
        const int64_t begin = static_cast<int64_t>(p) * kChunk;
        const int64_t count = (begin + kChunk < m) ? kChunk : (m - begin);
        const int64_t index = (static_cast<int64_t>(c) * parts + p) * 2;
        const double part_mean = partial[index];
        const double part_m2 = partial[index + 1];

        if (count > 0) {
            if (local_count == 0) {
                local_mean = part_mean;
                local_m2 = part_m2;
                local_count = count;
            } else {
                const double delta = part_mean - local_mean;
                const int64_t total = local_count + count;
                local_mean += delta * static_cast<double>(count) / total;
                local_m2 += part_m2
                    + delta * delta * static_cast<double>(local_count) * count / total;
                local_count = total;
            }
        }
    }

    __shared__ double means[kThreads];
    __shared__ double m2s[kThreads];
    __shared__ int64_t counts[kThreads];

    means[threadIdx.x] = local_mean;
    m2s[threadIdx.x] = local_m2;
    counts[threadIdx.x] = local_count;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const int64_t na = counts[threadIdx.x];
            const int64_t nb = counts[threadIdx.x + stride];
            if (nb > 0) {
                if (na == 0) {
                    means[threadIdx.x] = means[threadIdx.x + stride];
                    m2s[threadIdx.x] = m2s[threadIdx.x + stride];
                    counts[threadIdx.x] = nb;
                } else {
                    const double delta =
                        means[threadIdx.x + stride] - means[threadIdx.x];
                    const int64_t total = na + nb;
                    means[threadIdx.x] += delta * static_cast<double>(nb) / total;
                    m2s[threadIdx.x] += m2s[threadIdx.x + stride]
                        + delta * delta * static_cast<double>(na) * nb / total;
                    counts[threadIdx.x] = total;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const double mu = means[0];
        double variance = m2s[0] / static_cast<double>(m);
        if (variance < 0.0) variance = 0.0;

        const float mu_f = static_cast<float>(mu);
        const float var_f = static_cast<float>(variance);
        mean[c] = mu_f;
        var[c] = var_f;

        const float factor = (momentum >= 0.0f)
            ? momentum
            : (1.0f / static_cast<float>(num_batches_tracked[0]));
        const float unbiased_var = (m > 1)
            ? var_f * (static_cast<float>(m) / static_cast<float>(m - 1))
            : var_f;

        running_mean[c] = (1.0f - factor) * running_mean[c] + factor * mu_f;
        running_var[c] = (1.0f - factor) * running_var[c] + factor * unbiased_var;
    }
}

__global__ void batch_norm_apply_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* mean,
    const float* var,
    float* out,
    int64_t n,
    int64_t spatial,
    int channels,
    float eps
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int c = static_cast<int>((i / spatial) % channels);
        float value = (x[i] - mean[c]) * rsqrtf(var[c] + eps);
        value = value * weight[c] + bias[c];
        out[i] = value;
    }
}

torch::Tensor batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    double eps,
    double momentum
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda() &&
                num_batches_tracked.is_cuda(),
                "batch norm parameters and buffers must be on CUDA");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t m = x.size(0) * spatial;
    TORCH_CHECK(!training || m > 1,
                "training batch norm requires more than one value per channel");

    auto out = torch::empty(x.sizes(), x.options());
    const int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    torch::Tensor mean;
    torch::Tensor var;

    if (training) {
        mean = torch::empty({channels}, x.options());
        var = torch::empty({channels}, x.options());

        const int parts = static_cast<int>((m + kChunk - 1) / kChunk);
        auto partial = torch::empty(
            {channels, parts, 2}, x.options().dtype(at::kDouble));

        batch_norm_partial_kernel<<<
            dim3(channels, parts), kThreads, 0, stream
        >>>(
            x.data_ptr<float>(),
            partial.data_ptr<double>(),
            num_batches_tracked.data_ptr<int64_t>(),
            m,
            spatial,
            channels
        );

        batch_norm_finalize_kernel<<<channels, kThreads, 0, stream>>>(
            partial.data_ptr<double>(),
            mean.data_ptr<float>(),
            var.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            m,
            parts,
            static_cast<float>(momentum)
        );
    } else {
        mean = running_mean;
        var = running_var;
    }

    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    batch_norm_apply_kernel<<<blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>(),
        out.data_ptr<float>(),
        n,
        spatial,
        channels,
        static_cast<float>(eps)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="residual_block_custom_bn_cuda",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


def _batch_norm_cuda(x, bn):
    momentum = -1.0 if bn.momentum is None else float(bn.momentum)
    return _get_ext().batch_norm(
        x,
        bn.weight,
        bn.bias,
        bn.running_mean,
        bn.running_var,
        bn.num_batches_tracked,
        bn.training,
        float(bn.eps),
        momentum,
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
        identity = _batch_norm_cuda(self.downsample[0](x), self.downsample[1])

        out = self.relu(_batch_norm_cuda(self.conv1(x), self.bn1))
        out = _batch_norm_cuda(self.conv2(out), self.bn2)

        return _get_ext().fused_add_relu(out, identity)
