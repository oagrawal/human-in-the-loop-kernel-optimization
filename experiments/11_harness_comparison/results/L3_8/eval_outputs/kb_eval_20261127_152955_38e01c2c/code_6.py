import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_bn_cpp = r"""
torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    bool use_batch_stats, bool update_stats,
    double eps, double momentum);

torch::Tensor bn_residual_relu_cuda(
    torch::Tensor a, torch::Tensor b,
    torch::Tensor wa, torch::Tensor ba,
    torch::Tensor rma, torch::Tensor rva,
    torch::Tensor wb, torch::Tensor bb,
    torch::Tensor rmb, torch::Tensor rvb,
    bool use_batch_stats, bool update_stats,
    double eps_a, double momentum_a,
    double eps_b, double momentum_b);
"""

_bn_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kThreads = 256;

__device__ __forceinline__ int64_t element_offset(
    int64_t j, int c, int64_t channels, int64_t spatial) {
    const int64_t n = j / spatial;
    const int64_t s = j - n * spatial;
    return (n * channels + c) * spatial + s;
}

__global__ void bn_relu_kernel(
    const float* x, const float* weight, const float* bias,
    float* running_mean, float* running_var, float* out,
    int64_t channels, int64_t spatial, int64_t samples,
    bool use_batch_stats, bool update_stats, float eps, float momentum) {

    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sums[kThreads];
    __shared__ float squares[kThreads];

    float mean;
    float var;
    if (use_batch_stats) {
        float local_sum = 0.0f;
        float local_sq = 0.0f;
        for (int64_t j = tid; j < samples; j += blockDim.x) {
            const float v = x[element_offset(j, c, channels, spatial)];
            local_sum += v;
            local_sq += v * v;
        }
        sums[tid] = local_sum;
        squares[tid] = local_sq;
        __syncthreads();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sums[tid] += sums[tid + stride];
                squares[tid] += squares[tid + stride];
            }
            __syncthreads();
        }

        mean = sums[0] / static_cast<float>(samples);
        var = fmaxf(squares[0] / static_cast<float>(samples) - mean * mean, 0.0f);
        if (update_stats && tid == 0) {
            const float unbiased_var = samples > 1
                ? var * (static_cast<float>(samples) /
                         static_cast<float>(samples - 1))
                : var;
            running_mean[c] =
                (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] =
                (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
        }
    } else {
        mean = running_mean[c];
        var = running_var[c];
    }

    const float scale = weight[c] * rsqrtf(var + eps);
    const float shift = bias[c];
    for (int64_t j = tid; j < samples; j += blockDim.x) {
        const int64_t idx = element_offset(j, c, channels, spatial);
        const float v = (x[idx] - mean) * scale + shift;
        out[idx] = v < 0.0f ? 0.0f : v;
    }
}

__global__ void bn_residual_relu_kernel(
    const float* a, const float* b,
    const float* wa, const float* ba, float* rma, float* rva,
    const float* wb, const float* bb, float* rmb, float* rvb,
    float* out, int64_t channels, int64_t spatial, int64_t samples,
    bool use_batch_stats, bool update_stats,
    float eps_a, float momentum_a, float eps_b, float momentum_b) {

    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sum_a[kThreads];
    __shared__ float sq_a[kThreads];
    __shared__ float sum_b[kThreads];
    __shared__ float sq_b[kThreads];

    float mean_a, var_a, mean_b, var_b;
    if (use_batch_stats) {
        float la = 0.0f, lqa = 0.0f, lb = 0.0f, lqb = 0.0f;
        for (int64_t j = tid; j < samples; j += blockDim.x) {
            const int64_t idx = element_offset(j, c, channels, spatial);
            const float va = a[idx];
            const float vb = b[idx];
            la += va;
            lqa += va * va;
            lb += vb;
            lqb += vb * vb;
        }
        sum_a[tid] = la;
        sq_a[tid] = lqa;
        sum_b[tid] = lb;
        sq_b[tid] = lqb;
        __syncthreads();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sum_a[tid] += sum_a[tid + stride];
                sq_a[tid] += sq_a[tid + stride];
                sum_b[tid] += sum_b[tid + stride];
                sq_b[tid] += sq_b[tid + stride];
            }
            __syncthreads();
        }

        const float inv_samples = 1.0f / static_cast<float>(samples);
        mean_a = sum_a[0] * inv_samples;
        mean_b = sum_b[0] * inv_samples;
        var_a = fmaxf(sq_a[0] * inv_samples - mean_a * mean_a, 0.0f);
        var_b = fmaxf(sq_b[0] * inv_samples - mean_b * mean_b, 0.0f);

        if (update_stats && tid == 0) {
            const float correction = samples > 1
                ? static_cast<float>(samples) / static_cast<float>(samples - 1)
                : 1.0f;
            rma[c] = (1.0f - momentum_a) * rma[c] + momentum_a * mean_a;
            rva[c] = (1.0f - momentum_a) * rva[c] +
                     momentum_a * var_a * correction;
            rmb[c] = (1.0f - momentum_b) * rmb[c] + momentum_b * mean_b;
            rvb[c] = (1.0f - momentum_b) * rvb[c] +
                     momentum_b * var_b * correction;
        }
    } else {
        mean_a = rma[c];
        var_a = rva[c];
        mean_b = rmb[c];
        var_b = rvb[c];
    }

    const float scale_a = wa[c] * rsqrtf(var_a + eps_a);
    const float scale_b = wb[c] * rsqrtf(var_b + eps_b);
    const float bias_a = ba[c];
    const float bias_b = bb[c];

    for (int64_t j = tid; j < samples; j += blockDim.x) {
        const int64_t idx = element_offset(j, c, channels, spatial);
        const float va = (a[idx] - mean_a) * scale_a + bias_a;
        const float vb = (b[idx] - mean_b) * scale_b + bias_b;
        const float v = va + vb;
        out[idx] = v < 0.0f ? 0.0f : v;
    }
}

torch::Tensor bn_relu_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    bool use_batch_stats, bool update_stats,
    double eps, double momentum) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32,
                "x must be a CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(),
                "x must be contiguous NCHW");
    TORCH_CHECK(x.size(0) * x.size(2) * x.size(3) > 1 || !use_batch_stats,
                "BatchNorm training requires more than one value per channel");

    auto out = torch::empty_like(x);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t samples = x.size(0) * spatial;

    bn_relu_kernel<<<static_cast<unsigned int>(channels), kThreads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        out.data_ptr<float>(), channels, spatial, samples,
        use_batch_stats, update_stats, static_cast<float>(eps),
        static_cast<float>(momentum));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor bn_residual_relu_cuda(
    torch::Tensor a, torch::Tensor b,
    torch::Tensor wa, torch::Tensor ba,
    torch::Tensor rma, torch::Tensor rva,
    torch::Tensor wb, torch::Tensor bb,
    torch::Tensor rmb, torch::Tensor rvb,
    bool use_batch_stats, bool update_stats,
    double eps_a, double momentum_a, double eps_b, double momentum_b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() &&
                a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "inputs must be CUDA float32 tensors");
    TORCH_CHECK(a.sizes() == b.sizes() && a.dim() == 4 &&
                a.is_contiguous() && b.is_contiguous(),
                "inputs must be matching contiguous NCHW tensors");
    TORCH_CHECK(a.size(0) * a.size(2) * a.size(3) > 1 || !use_batch_stats,
                "BatchNorm training requires more than one value per channel");

    auto out = torch::empty_like(a);
    const int64_t channels = a.size(1);
    const int64_t spatial = a.size(2) * a.size(3);
    const int64_t samples = a.size(0) * spatial;

    bn_residual_relu_kernel<<<static_cast<unsigned int>(channels), kThreads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(),
        wa.data_ptr<float>(), ba.data_ptr<float>(),
        rma.data_ptr<float>(), rva.data_ptr<float>(),
        wb.data_ptr<float>(), bb.data_ptr<float>(),
        rmb.data_ptr<float>(), rvb.data_ptr<float>(),
        out.data_ptr<float>(), channels, spatial, samples,
        use_batch_stats, update_stats,
        static_cast<float>(eps_a), static_cast<float>(momentum_a),
        static_cast<float>(eps_b), static_cast<float>(momentum_b));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_bn_ext = load_inline(
    name="resnet_fused_batchnorm_ext",
    cpp_sources=_bn_cpp,
    cuda_sources=_bn_cuda,
    functions=["bn_relu_cuda", "bn_residual_relu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _bn_call_options(bn):
    use_batch_stats = bn.training or not bn.track_running_stats
    update_stats = bn.training and bn.track_running_stats
    momentum = 0.0 if bn.momentum is None else float(bn.momentum)

    if update_stats:
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)
            if bn.momentum is None:
                momentum = 1.0 / float(bn.num_batches_tracked.item())

    return use_batch_stats, update_stats, momentum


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
        use_batch, update, momentum = _bn_call_options(self.bn1)
        out = _bn_ext.bn_relu_cuda(
            out, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            use_batch, update, self.bn1.eps, momentum
        )

        out = self.conv2(out)
        identity = self.downsample[0](x)

        use_batch2, update2, momentum2 = _bn_call_options(self.bn2)
        down_bn = self.downsample[1]
        use_batch3, update3, momentum3 = _bn_call_options(down_bn)

        out = _bn_ext.bn_residual_relu_cuda(
            out, identity,
            self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            down_bn.weight, down_bn.bias,
            down_bn.running_mean, down_bn.running_var,
            use_batch2, update2,
            self.bn2.eps, momentum2,
            down_bn.eps, momentum3
        )
        return out
