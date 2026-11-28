import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_bn_relu(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double eps,
    bool training,
    double factor);

torch::Tensor fused_residual_bn_relu(
    torch::Tensor main,
    torch::Tensor shortcut,
    torch::Tensor main_weight,
    torch::Tensor main_bias,
    torch::Tensor main_running_mean,
    torch::Tensor main_running_var,
    torch::Tensor shortcut_weight,
    torch::Tensor shortcut_bias,
    torch::Tensor shortcut_running_mean,
    torch::Tensor shortcut_running_var,
    double main_eps,
    double shortcut_eps,
    bool main_training,
    bool shortcut_training,
    double main_factor,
    double shortcut_factor);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <utility>

__global__ void batch_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ mean_out,
    float* __restrict__ var_out,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int C,
    int S,
    int N,
    float factor)
{
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int M = N * S;

    float local_sum = 0.0f;
    float local_sq = 0.0f;

    for (int m = tid; m < M; m += blockDim.x) {
        const int n = m / S;
        const int s = m - n * S;
        const float v = x[(n * C + c) * S + s];
        local_sum += v;
        local_sq += v * v;
    }

    __shared__ float sums[256];
    __shared__ float squares[256];
    sums[tid] = local_sum;
    squares[tid] = local_sq;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sums[tid] += sums[tid + offset];
            squares[tid] += squares[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float count = static_cast<float>(M);
        const float mean = sums[0] / count;
        const float var = fmaxf(squares[0] / count - mean * mean, 0.0f);

        mean_out[c] = mean;
        var_out[c] = var;

        // BatchNorm uses the unbiased estimate when updating running_var.
        const float unbiased_var =
            (M > 1) ? var * (count / (count - 1.0f)) : var;
        running_mean[c] = (1.0f - factor) * running_mean[c] + factor * mean;
        running_var[c] =
            (1.0f - factor) * running_var[c] + factor * unbiased_var;
    }
}

__global__ void bn_relu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ mean,
    const float* __restrict__ var,
    float* __restrict__ out,
    int64_t numel,
    int C,
    int S,
    float eps)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    const int c = static_cast<int>((idx / S) % C);
    const float scale = weight[c] * rsqrtf(var[c] + eps);
    const float shift = bias[c] - mean[c] * scale;
    const float y = fmaf(x[idx], scale, shift);
    out[idx] = fmaxf(y, 0.0f);
}

__global__ void residual_bn_relu_kernel(
    const float* __restrict__ main,
    const float* __restrict__ shortcut,
    const float* __restrict__ main_weight,
    const float* __restrict__ main_bias,
    const float* __restrict__ main_mean,
    const float* __restrict__ main_var,
    const float* __restrict__ shortcut_weight,
    const float* __restrict__ shortcut_bias,
    const float* __restrict__ shortcut_mean,
    const float* __restrict__ shortcut_var,
    float* __restrict__ out,
    int64_t numel,
    int C,
    int S,
    float main_eps,
    float shortcut_eps)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }

    const int c = static_cast<int>((idx / S) % C);

    const float main_scale = main_weight[c] * rsqrtf(main_var[c] + main_eps);
    const float main_shift = main_bias[c] - main_mean[c] * main_scale;
    const float shortcut_scale =
        shortcut_weight[c] * rsqrtf(shortcut_var[c] + shortcut_eps);
    const float shortcut_shift =
        shortcut_bias[c] - shortcut_mean[c] * shortcut_scale;

    const float main_y = fmaf(main[idx], main_scale, main_shift);
    const float shortcut_y =
        fmaf(shortcut[idx], shortcut_scale, shortcut_shift);
    out[idx] = fmaxf(main_y + shortcut_y, 0.0f);
}

static std::pair<torch::Tensor, torch::Tensor> get_stats(
    const torch::Tensor& x,
    const torch::Tensor& running_mean,
    const torch::Tensor& running_var,
    bool training,
    float factor,
    cudaStream_t stream)
{
    if (!training) {
        return {running_mean, running_var};
    }

    const int C = static_cast<int>(x.size(1));
    const int S = static_cast<int>(x.size(2) * x.size(3));
    const int N = static_cast<int>(x.size(0));

    auto mean = torch::empty({C}, x.options());
    auto var = torch::empty({C}, x.options());

    batch_stats_kernel<<<C, 256, 0, stream>>>(
        x.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        C, S, N, factor);

    return {mean, var};
}

torch::Tensor fused_bn_relu(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double eps,
    bool training,
    double factor)
{
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int C = static_cast<int>(x.size(1));
    const int S = static_cast<int>(x.size(2) * x.size(3));
    auto stats = get_stats(
        x, running_mean, running_var, training,
        static_cast<float>(factor), stream);

    auto out = torch::empty_like(x);
    const int64_t numel = x.numel();
    const int blocks = static_cast<int>((numel + 255) / 256);

    bn_relu_kernel<<<blocks, 256, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        stats.first.data_ptr<float>(),
        stats.second.data_ptr<float>(),
        out.data_ptr<float>(),
        numel, C, S, static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor fused_residual_bn_relu(
    torch::Tensor main,
    torch::Tensor shortcut,
    torch::Tensor main_weight,
    torch::Tensor main_bias,
    torch::Tensor main_running_mean,
    torch::Tensor main_running_var,
    torch::Tensor shortcut_weight,
    torch::Tensor shortcut_bias,
    torch::Tensor shortcut_running_mean,
    torch::Tensor shortcut_running_var,
    double main_eps,
    double shortcut_eps,
    bool main_training,
    bool shortcut_training,
    double main_factor,
    double shortcut_factor)
{
    c10::cuda::CUDAGuard guard(main.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int C = static_cast<int>(main.size(1));
    const int S = static_cast<int>(main.size(2) * main.size(3));

    auto main_stats = get_stats(
        main, main_running_mean, main_running_var,
        main_training, static_cast<float>(main_factor), stream);
    auto shortcut_stats = get_stats(
        shortcut, shortcut_running_mean, shortcut_running_var,
        shortcut_training, static_cast<float>(shortcut_factor), stream);

    auto out = torch::empty_like(main);
    const int64_t numel = main.numel();
    const int blocks = static_cast<int>((numel + 255) / 256);

    residual_bn_relu_kernel<<<blocks, 256, 0, stream>>>(
        main.data_ptr<float>(),
        shortcut.data_ptr<float>(),
        main_weight.data_ptr<float>(),
        main_bias.data_ptr<float>(),
        main_stats.first.data_ptr<float>(),
        main_stats.second.data_ptr<float>(),
        shortcut_weight.data_ptr<float>(),
        shortcut_bias.data_ptr<float>(),
        shortcut_stats.first.data_ptr<float>(),
        shortcut_stats.second.data_ptr<float>(),
        out.data_ptr<float>(),
        numel, C, S,
        static_cast<float>(main_eps),
        static_cast<float>(shortcut_eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_FUSED_EXT = None


def _get_fused_ext():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="resblock_fused_bn_cuda",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_bn_relu", "fused_residual_bn_relu"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _FUSED_EXT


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

    @staticmethod
    def _batch_norm_args(bn):
        training = bn.training
        factor = 0.0
        if training:
            with torch.no_grad():
                bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                factor = 1.0 / float(bn.num_batches_tracked.item())
            else:
                factor = float(bn.momentum)
        return training, factor

    def forward(self, x):
        ext = _get_fused_ext()

        out = self.conv1(x)
        training1, factor1 = self._batch_norm_args(self.bn1)
        out = ext.fused_bn_relu(
            out,
            self.bn1.weight,
            self.bn1.bias,
            self.bn1.running_mean,
            self.bn1.running_var,
            self.bn1.eps,
            training1,
            factor1,
        )

        out = self.conv2(out)
        identity = self.downsample[0](x)

        training2, factor2 = self._batch_norm_args(self.bn2)
        shortcut_bn = self.downsample[1]
        training_shortcut, factor_shortcut = self._batch_norm_args(shortcut_bn)

        return ext.fused_residual_bn_relu(
            out,
            identity,
            self.bn2.weight,
            self.bn2.bias,
            self.bn2.running_mean,
            self.bn2.running_var,
            shortcut_bn.weight,
            shortcut_bn.bias,
            shortcut_bn.running_mean,
            shortcut_bn.running_var,
            self.bn2.eps,
            shortcut_bn.eps,
            training2,
            training_shortcut,
            factor2,
            factor_shortcut,
        )
