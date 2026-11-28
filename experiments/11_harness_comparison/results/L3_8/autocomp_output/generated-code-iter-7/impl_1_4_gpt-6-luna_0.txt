import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_bn_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor residual,
    bool has_residual,
    bool training,
    bool relu,
    double eps,
    double momentum
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_bn", &fused_bn_cuda, "BatchNorm with fused output epilogue");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void bn_partial_kernel(
    const float* x,
    float* partial,
    int64_t spatial,
    int64_t m,
    int channels,
    int chunks
) {
    const int c = blockIdx.y;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t begin = static_cast<int64_t>(chunk) * 1024;
    const int64_t end = (begin + 1024 < m) ? begin + 1024 : m;

    __shared__ float sums[256];
    __shared__ float sums_sq[256];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int64_t j = begin + tid; j < end; j += 256) {
        const int64_t n = j / spatial;
        const int64_t s = j - n * spatial;
        const float v = x[(n * channels + c) * spatial + s];
        sum += v;
        sum_sq += v * v;
    }

    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sums[tid] += sums[tid + offset];
            sums_sq[tid] += sums_sq[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t p = (static_cast<int64_t>(c) * chunks + chunk) * 2;
        partial[p] = sums[0];
        partial[p + 1] = sums_sq[0];
    }
}

__global__ void bn_stats_kernel(
    const float* partial,
    const float* running_mean,
    const float* running_var,
    float* mean_out,
    float* invstd_out,
    int64_t m,
    int chunks,
    bool training,
    float eps,
    float momentum
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    if (!training) {
        if (tid == 0) {
            mean_out[c] = running_mean[c];
            invstd_out[c] = rsqrtf(running_var[c] + eps);
        }
        return;
    }

    __shared__ float sums[256];
    __shared__ float sums_sq[256];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int k = tid; k < chunks; k += 256) {
        const int64_t p = (static_cast<int64_t>(c) * chunks + k) * 2;
        sum += partial[p];
        sum_sq += partial[p + 1];
    }
    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sums[tid] += sums[tid + offset];
            sums_sq[tid] += sums_sq[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float count = static_cast<float>(m);
        const float mean = sums[0] / count;
        float var = sums_sq[0] / count - mean * mean;
        if (var < 0.0f) var = 0.0f;

        mean_out[c] = mean;
        invstd_out[c] = rsqrtf(var + eps);

        const float unbiased = (m > 1)
            ? var * (count / static_cast<float>(m - 1))
            : var;
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
        running_var[c] = (1.0f - momentum) * running_var[c] + momentum * unbiased;
    }
}

__global__ void bn_output_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* mean,
    const float* invstd,
    const float* residual,
    float* out,
    int64_t n,
    int64_t spatial,
    int channels,
    bool has_residual,
    bool relu
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int c = static_cast<int>((i / spatial) % channels);
    float v = (x[i] - mean[c]) * invstd[c];
    v = v * weight[c] + bias[c];

    if (has_residual) v += residual[i];
    if (relu && v < 0.0f) v = 0.0f;
    out[i] = v;
}

torch::Tensor fused_bn_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor residual,
    bool has_residual,
    bool training,
    bool relu,
    double eps,
    double momentum
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                "input must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "input must be a contiguous NCHW tensor");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda() &&
                running_mean.is_cuda() && running_var.is_cuda(),
                "BatchNorm parameters and running statistics must be CUDA tensors");

    c10::cuda::CUDAGuard guard(x.device());

    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t m = x.size(0) * spatial;
    const int64_t n = x.numel();
    auto out = torch::empty_like(x);

    if (n == 0) return out;

    const int chunks = static_cast<int>((m + 1023) / 1024);
    auto means = torch::empty({channels}, x.options());
    auto invstds = torch::empty({channels}, x.options());
    auto partial = torch::empty(
        {channels, training ? chunks : 1, 2}, x.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device());

    if (training && m > 0) {
        bn_partial_kernel<<<dim3(chunks, channels), 256, 0, stream>>>(
            x.data_ptr<float>(),
            partial.data_ptr<float>(),
            spatial,
            m,
            channels,
            chunks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (m > 0) {
        bn_stats_kernel<<<channels, 256, 0, stream>>>(
            partial.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            means.data_ptr<float>(),
            invstds.data_ptr<float>(),
            m,
            training ? chunks : 0,
            training,
            static_cast<float>(eps),
            static_cast<float>(momentum));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        bn_output_kernel<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            means.data_ptr<float>(),
            invstds.data_ptr<float>(),
            residual.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            spatial,
            channels,
            has_residual,
            relu);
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
            name="residual_add_relu_fused_bn_custom",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


class _FusedBatchNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        bias,
        running_mean,
        running_var,
        residual,
        has_residual,
        training,
        relu,
        eps,
        momentum,
    ):
        ctx.has_residual = bool(has_residual)
        ctx.training = bool(training)
        ctx.relu = bool(relu)
        ctx.eps = float(eps)

        y = _get_fused_ext().fused_bn(
            x,
            weight,
            bias,
            running_mean,
            running_var,
            residual,
            ctx.has_residual,
            ctx.training,
            ctx.relu,
            ctx.eps,
            float(momentum),
        )
        ctx.save_for_backward(x, weight, y, running_mean, running_var)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, y, running_mean, running_var = ctx.saved_tensors
        grad = grad_output

        if ctx.relu:
            grad = grad * (y > 0).to(grad.dtype)

        dims = (0, 2, 3)
        count = x.shape[0] * x.shape[2] * x.shape[3]

        if ctx.training:
            mean = x.mean(dim=dims, keepdim=True)
            var = x.var(dim=dims, unbiased=False, keepdim=True)
            invstd = torch.rsqrt(var + ctx.eps)
            xhat = (x - mean) * invstd
        else:
            mean = running_mean.view(1, -1, 1, 1)
            invstd = torch.rsqrt(running_var.view(1, -1, 1, 1) + ctx.eps)
            xhat = (x - mean) * invstd

        grad_bias = grad.sum(dim=dims)
        grad_weight = (grad * xhat).sum(dim=dims)
        channel_scale = (weight.view(1, -1, 1, 1) * invstd)

        if ctx.training:
            sum_grad = grad.sum(dim=dims, keepdim=True)
            sum_grad_xhat = (grad * xhat).sum(dim=dims, keepdim=True)
            grad_x = channel_scale * (
                grad - sum_grad / count - xhat * (sum_grad_xhat / count)
            )
        else:
            grad_x = grad * channel_scale

        grad_residual = grad if ctx.has_residual else None
        return (
            grad_x,
            grad_weight,
            grad_bias,
            None,
            None,
            grad_residual,
            None,
            None,
            None,
            None,
            None,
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

    def _batch_norm_epilogue(self, bn, x, residual=None, relu=False):
        if bn.training:
            with torch.no_grad():
                bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                momentum = 1.0 / float(bn.num_batches_tracked.item())
            else:
                momentum = float(bn.momentum)
        else:
            momentum = 0.0

        has_residual = residual is not None
        residual_arg = x if residual is None else residual

        args = (
            x,
            bn.weight,
            bn.bias,
            bn.running_mean,
            bn.running_var,
            residual_arg,
            has_residual,
            bn.training,
            relu,
            float(bn.eps),
            momentum,
        )

        needs_grad = (
            torch.is_grad_enabled()
            and any(t is not None and t.requires_grad
                    for t in (x, bn.weight, bn.bias, residual))
        )
        if needs_grad:
            return _FusedBatchNormFunction.apply(*args)

        return _get_fused_ext().fused_bn(
            x,
            bn.weight,
            bn.bias,
            bn.running_mean,
            bn.running_var,
            residual_arg,
            has_residual,
            bn.training,
            relu,
            float(bn.eps),
            momentum,
        )

    def forward(self, x):
        identity = self._batch_norm_epilogue(
            self.downsample[1], self.downsample[0](x)
        )

        out = self._batch_norm_epilogue(
            self.bn1, self.conv1(x), relu=True
        )
        out = self.conv2(out)

        return self._batch_norm_epilogue(
            self.bn2, out, residual=identity, relu=True
        )
