import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool use_batch_stats,
    bool update_running_stats,
    bool cumulative_momentum,
    double momentum,
    double eps,
    bool relu
);

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_batch_norm", &fused_batch_norm_cuda,
          "Fused BatchNorm and optional ReLU");
    m.def("fused_add_relu", &fused_add_relu_cuda,
          "Fused residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

constexpr int BN_THREADS = 256;
constexpr int BN_CHUNK = 1024;

__global__ void bn_partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    int64_t plane,
    int64_t spatial,
    int channels,
    int chunks
) {
    const int chunk = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t start = static_cast<int64_t>(chunk) * BN_CHUNK;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int j = tid; j < BN_CHUNK; j += blockDim.x) {
        const int64_t i = start + j;
        if (i < plane) {
            const int64_t offset =
                (i / spatial) * channels * spatial +
                static_cast<int64_t>(c) * spatial + (i % spatial);
            const float value = x[offset];
            sum += value;
            sq_sum += value * value;
        }
    }

    __shared__ float sums[BN_THREADS];
    __shared__ float sq_sums[BN_THREADS];
    sums[tid] = sum;
    sq_sums[tid] = sq_sum;
    __syncthreads();

    for (int stride = BN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sq_sums[tid] += sq_sums[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t idx = static_cast<int64_t>(c) * chunks + chunk;
        partial_sum[idx] = sums[0];
        partial_sq_sum[idx] = sq_sums[0];
    }
}

__global__ void bn_finalize_stats_kernel(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq_sum,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    const int64_t* __restrict__ num_batches_tracked,
    float* __restrict__ mean_out,
    float* __restrict__ inv_std_out,
    int64_t plane,
    int channels,
    int chunks,
    bool use_batch_stats,
    bool update_running_stats,
    bool cumulative_momentum,
    float momentum,
    float eps
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float sums[BN_THREADS];
    __shared__ float sq_sums[BN_THREADS];

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (use_batch_stats) {
        for (int p = tid; p < chunks; p += blockDim.x) {
            const int64_t idx = static_cast<int64_t>(c) * chunks + p;
            sum += partial_sum[idx];
            sq_sum += partial_sq_sum[idx];
        }
    }

    sums[tid] = sum;
    sq_sums[tid] = sq_sum;
    __syncthreads();

    for (int stride = BN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sq_sums[tid] += sq_sums[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean;
        float variance;

        if (use_batch_stats) {
            mean = sums[0] / static_cast<float>(plane);
            variance = fmaxf(
                sq_sums[0] / static_cast<float>(plane) - mean * mean,
                0.0f
            );

            if (update_running_stats) {
                float alpha = momentum;
                if (cumulative_momentum) {
                    alpha = 1.0f / static_cast<float>(*num_batches_tracked);
                }

                const float unbiased_var =
                    plane > 1
                        ? variance * (static_cast<float>(plane) /
                                      static_cast<float>(plane - 1))
                        : variance;

                running_mean[c] =
                    (1.0f - alpha) * running_mean[c] + alpha * mean;
                running_var[c] =
                    (1.0f - alpha) * running_var[c] + alpha * unbiased_var;
            }
        } else {
            mean = running_mean[c];
            variance = running_var[c];
        }

        mean_out[c] = mean;
        inv_std_out[c] = rsqrtf(variance + eps);
    }
}

__global__ void bn_apply_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels,
    bool has_weight,
    bool has_bias,
    bool relu
) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < total) {
        const int c = static_cast<int>((i / spatial) % channels);
        float value = (x[i] - mean[c]) * inv_std[c];

        if (has_weight) {
            value *= weight[c];
        }
        if (has_bias) {
            value += bias[c];
        }
        if (relu && value < 0.0f) {
            value = 0.0f;
        }

        out[i] = value;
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

torch::Tensor fused_batch_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool use_batch_stats,
    bool update_running_stats,
    bool cumulative_momentum,
    double momentum,
    double eps,
    bool relu
) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.dim() == 4, "input must be NCHW");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto input = x.contiguous();

    const int64_t n = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int64_t spatial = h * w;
    const int64_t plane = n * spatial;
    const int64_t total = n * channels * spatial;

    auto out = torch::empty(input.sizes(), input.options());
    if (total == 0) {
        return out;
    }

    TORCH_CHECK(spatial > 0, "BatchNorm requires non-empty spatial dimensions");
    TORCH_CHECK(
        !use_batch_stats || plane > 1,
        "Expected more than 1 value per channel when using batch statistics"
    );

    auto mean = torch::empty({channels}, input.options());
    auto inv_std = torch::empty({channels}, input.options());
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const float* weight_ptr =
        weight.numel() ? weight.data_ptr<float>() : nullptr;
    const float* bias_ptr =
        bias.numel() ? bias.data_ptr<float>() : nullptr;
    float* running_mean_ptr =
        running_mean.numel() ? running_mean.data_ptr<float>() : nullptr;
    float* running_var_ptr =
        running_var.numel() ? running_var.data_ptr<float>() : nullptr;
    const int64_t* count_ptr =
        num_batches_tracked.numel()
            ? num_batches_tracked.data_ptr<int64_t>()
            : nullptr;

    const int chunks =
        static_cast<int>((plane + BN_CHUNK - 1) / BN_CHUNK);

    torch::Tensor partial_sum;
    torch::Tensor partial_sq_sum;

    if (use_batch_stats) {
        partial_sum = torch::empty({channels, chunks}, input.options());
        partial_sq_sum = torch::empty({channels, chunks}, input.options());

        bn_partial_stats_kernel<<<
            dim3(chunks, channels), BN_THREADS, 0, stream
        >>>(
            input.data_ptr<float>(),
            partial_sum.data_ptr<float>(),
            partial_sq_sum.data_ptr<float>(),
            plane,
            spatial,
            channels,
            chunks
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    bn_finalize_stats_kernel<<<channels, BN_THREADS, 0, stream>>>(
        use_batch_stats ? partial_sum.data_ptr<float>() : nullptr,
        use_batch_stats ? partial_sq_sum.data_ptr<float>() : nullptr,
        running_mean_ptr,
        running_var_ptr,
        count_ptr,
        mean.data_ptr<float>(),
        inv_std.data_ptr<float>(),
        plane,
        channels,
        chunks,
        use_batch_stats,
        update_running_stats,
        cumulative_momentum,
        static_cast<float>(momentum),
        static_cast<float>(eps)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int apply_blocks = static_cast<int>((total + 255) / 256);
    bn_apply_kernel<<<apply_blocks, 256, 0, stream>>>(
        input.data_ptr<float>(),
        weight_ptr,
        bias_ptr,
        mean.data_ptr<float>(),
        inv_std.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        spatial,
        channels,
        weight_ptr != nullptr,
        bias_ptr != nullptr,
        relu
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat &&
                    b.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");

    c10::cuda::CUDAGuard device_guard(a.device());
    auto aa = a.contiguous();
    auto bb = b.contiguous();
    auto out = torch::empty(aa.sizes(), aa.options());
    const int64_t n = aa.numel();

    if (n > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fused_add_relu_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(aa.get_device())
        >>>(aa.data_ptr<float>(), bb.data_ptr<float>(), out.data_ptr<float>(), n);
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
            name="residual_add_relu_bn_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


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
    def _apply_batch_norm(x, bn, relu=False):
        use_batch_stats = bn.training or not bn.track_running_stats
        update_running_stats = bn.training and bn.track_running_stats

        empty = x.new_empty((0,))
        weight = bn.weight if bn.weight is not None else empty
        bias = bn.bias if bn.bias is not None else empty
        running_mean = bn.running_mean if bn.running_mean is not None else empty
        running_var = bn.running_var if bn.running_var is not None else empty
        count = bn.num_batches_tracked if update_running_stats else empty

        if update_running_stats:
            bn.num_batches_tracked.add_(1)

        cumulative_momentum = bn.momentum is None
        momentum = 0.0 if cumulative_momentum else float(bn.momentum)

        return _get_fused_ext().fused_batch_norm(
            x,
            weight,
            bias,
            running_mean,
            running_var,
            count,
            use_batch_stats,
            update_running_stats,
            cumulative_momentum,
            momentum,
            float(bn.eps),
            relu,
        )

    def forward(self, x):
        identity = self.downsample[1](self.downsample[0](x))
        out = self.conv1(x)
        out = self._apply_batch_norm(out, self.bn1, relu=True)
        out = self.conv2(out)
        out = self._apply_batch_norm(out, self.bn2)
        return _get_fused_ext().fused_add_relu(out, identity)
