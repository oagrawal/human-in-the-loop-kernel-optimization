import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor bn_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double momentum,
    double eps,
    bool use_batch_stats,
    bool update_running_stats
);

torch::Tensor dual_bn_add_relu_cuda(
    torch::Tensor main_x,
    torch::Tensor identity_x,
    torch::Tensor main_weight,
    torch::Tensor main_bias,
    torch::Tensor main_running_mean,
    torch::Tensor main_running_var,
    double main_momentum,
    double main_eps,
    bool main_use_batch_stats,
    bool main_update_running_stats,
    torch::Tensor identity_weight,
    torch::Tensor identity_bias,
    torch::Tensor identity_running_mean,
    torch::Tensor identity_running_var,
    double identity_momentum,
    double identity_eps,
    bool identity_use_batch_stats,
    bool identity_update_running_stats
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bn_relu", &bn_relu_cuda, "Channel BN fused with ReLU");
    m.def("dual_bn_add_relu", &dual_bn_add_relu_cuda,
          "Two channel BNs fused with residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

static constexpr int kThreads = 256;

__device__ __forceinline__ int64_t nchw_offset(
    int64_t i, int c, int channels, int64_t spatial
) {
    const int64_t n = i / spatial;
    const int64_t s = i - n * spatial;
    return (n * channels + c) * spatial + s;
}

__device__ __forceinline__ float block_sum(float* shared, float value) {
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

__device__ __forceinline__ float nonnegative_preserve_nan(float value) {
    // A comparison, unlike fmaxf, leaves NaNs unchanged.
    return (value < 0.0f) ? 0.0f : value;
}

__global__ void bn_relu_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* running_mean,
    float* running_var,
    float* out,
    int channels,
    int64_t spatial,
    int64_t m,
    float momentum,
    float eps,
    bool use_batch_stats,
    bool update_running_stats
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float shared_sum[kThreads];
    __shared__ float shared_sq[kThreads];

    float mean;
    float invstd;
    float batch_var = 0.0f;

    if (use_batch_stats) {
        float local_sum = 0.0f;
        float local_sq = 0.0f;

        for (int64_t i = tid; i < m; i += blockDim.x) {
            const float v = x[nchw_offset(i, c, channels, spatial)];
            local_sum += v;
            local_sq += v * v;
        }

        mean = block_sum(shared_sum, local_sum) / static_cast<float>(m);
        const float second_moment =
            block_sum(shared_sq, local_sq) / static_cast<float>(m);
        batch_var = nonnegative_preserve_nan(second_moment - mean * mean);
        invstd = rsqrtf(batch_var + eps);

        if (update_running_stats && tid == 0) {
            const float unbiased_var =
                (m > 1) ? batch_var * (static_cast<float>(m) /
                                       static_cast<float>(m - 1))
                        : batch_var;
            running_mean[c] =
                (1.0f - momentum) * running_mean[c] + momentum * mean;
            running_var[c] =
                (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
        }
    } else {
        mean = running_mean[c];
        invstd = rsqrtf(running_var[c] + eps);
    }

    const float gamma = weight[c];
    const float beta = bias[c];

    for (int64_t i = tid; i < m; i += blockDim.x) {
        const int64_t offset = nchw_offset(i, c, channels, spatial);
        float value = ((x[offset] - mean) * invstd) * gamma + beta;
        out[offset] = (value < 0.0f) ? 0.0f : value;
    }
}

__global__ void dual_bn_add_relu_kernel(
    const float* main_x,
    const float* identity_x,
    const float* main_weight,
    const float* main_bias,
    float* main_running_mean,
    float* main_running_var,
    const float* identity_weight,
    const float* identity_bias,
    float* identity_running_mean,
    float* identity_running_var,
    float* out,
    int channels,
    int64_t spatial,
    int64_t m,
    float main_momentum,
    float main_eps,
    bool main_use_batch_stats,
    bool main_update_running_stats,
    float identity_momentum,
    float identity_eps,
    bool identity_use_batch_stats,
    bool identity_update_running_stats
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float main_sum_shared[kThreads];
    __shared__ float main_sq_shared[kThreads];
    __shared__ float identity_sum_shared[kThreads];
    __shared__ float identity_sq_shared[kThreads];

    float main_mean;
    float main_invstd;
    float main_var = 0.0f;

    float identity_mean;
    float identity_invstd;
    float identity_var = 0.0f;

    if (main_use_batch_stats || identity_use_batch_stats) {
        float main_local_sum = 0.0f;
        float main_local_sq = 0.0f;
        float identity_local_sum = 0.0f;
        float identity_local_sq = 0.0f;

        for (int64_t i = tid; i < m; i += blockDim.x) {
            const int64_t offset = nchw_offset(i, c, channels, spatial);
            if (main_use_batch_stats) {
                const float v = main_x[offset];
                main_local_sum += v;
                main_local_sq += v * v;
            }
            if (identity_use_batch_stats) {
                const float v = identity_x[offset];
                identity_local_sum += v;
                identity_local_sq += v * v;
            }
        }

        if (main_use_batch_stats) {
            main_mean = block_sum(main_sum_shared, main_local_sum) /
                        static_cast<float>(m);
            const float second_moment =
                block_sum(main_sq_shared, main_local_sq) /
                static_cast<float>(m);
            main_var =
                nonnegative_preserve_nan(second_moment - main_mean * main_mean);
            main_invstd = rsqrtf(main_var + main_eps);
        } else {
            main_mean = main_running_mean[c];
            main_invstd = rsqrtf(main_running_var[c] + main_eps);
        }

        if (identity_use_batch_stats) {
            identity_mean =
                block_sum(identity_sum_shared, identity_local_sum) /
                static_cast<float>(m);
            const float second_moment =
                block_sum(identity_sq_shared, identity_local_sq) /
                static_cast<float>(m);
            identity_var = nonnegative_preserve_nan(
                second_moment - identity_mean * identity_mean);
            identity_invstd = rsqrtf(identity_var + identity_eps);
        } else {
            identity_mean = identity_running_mean[c];
            identity_invstd =
                rsqrtf(identity_running_var[c] + identity_eps);
        }
    } else {
        main_mean = main_running_mean[c];
        main_invstd = rsqrtf(main_running_var[c] + main_eps);
        identity_mean = identity_running_mean[c];
        identity_invstd = rsqrtf(identity_running_var[c] + identity_eps);
    }

    if (tid == 0) {
        if (main_update_running_stats) {
            const float unbiased_var =
                (m > 1) ? main_var * (static_cast<float>(m) /
                                      static_cast<float>(m - 1))
                        : main_var;
            main_running_mean[c] =
                (1.0f - main_momentum) * main_running_mean[c] +
                main_momentum * main_mean;
            main_running_var[c] =
                (1.0f - main_momentum) * main_running_var[c] +
                main_momentum * unbiased_var;
        }
        if (identity_update_running_stats) {
            const float unbiased_var =
                (m > 1) ? identity_var * (static_cast<float>(m) /
                                          static_cast<float>(m - 1))
                        : identity_var;
            identity_running_mean[c] =
                (1.0f - identity_momentum) * identity_running_mean[c] +
                identity_momentum * identity_mean;
            identity_running_var[c] =
                (1.0f - identity_momentum) * identity_running_var[c] +
                identity_momentum * unbiased_var;
        }
    }

    const float main_gamma = main_weight[c];
    const float main_beta = main_bias[c];
    const float identity_gamma = identity_weight[c];
    const float identity_beta = identity_bias[c];

    for (int64_t i = tid; i < m; i += blockDim.x) {
        const int64_t offset = nchw_offset(i, c, channels, spatial);
        const float main_value =
            ((main_x[offset] - main_mean) * main_invstd) *
                main_gamma +
            main_beta;
        const float identity_value =
            ((identity_x[offset] - identity_mean) * identity_invstd) *
                identity_gamma +
            identity_beta;

        const float sum = main_value + identity_value;
        out[offset] = (sum < 0.0f) ? 0.0f : sum;
    }
}

static void check_bn_input(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "input must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 4, "input must be NCHW");
}

torch::Tensor bn_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double momentum,
    double eps,
    bool use_batch_stats,
    bool update_running_stats
) {
    check_bn_input(x);
    c10::cuda::CUDAGuard guard(x.device());

    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);
    const int64_t m = x.size(0) * spatial;
    auto out = torch::empty_like(x);

    if (m > 0) {
        bn_relu_kernel<<<
            channels, kThreads, 0,
            at::cuda::getCurrentCUDAStream(x.get_device())
        >>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            out.data_ptr<float>(),
            channels, spatial, m,
            static_cast<float>(momentum),
            static_cast<float>(eps),
            use_batch_stats,
            update_running_stats
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor dual_bn_add_relu_cuda(
    torch::Tensor main_x,
    torch::Tensor identity_x,
    torch::Tensor main_weight,
    torch::Tensor main_bias,
    torch::Tensor main_running_mean,
    torch::Tensor main_running_var,
    double main_momentum,
    double main_eps,
    bool main_use_batch_stats,
    bool main_update_running_stats,
    torch::Tensor identity_weight,
    torch::Tensor identity_bias,
    torch::Tensor identity_running_mean,
    torch::Tensor identity_running_var,
    double identity_momentum,
    double identity_eps,
    bool identity_use_batch_stats,
    bool identity_update_running_stats
) {
    check_bn_input(main_x);
    check_bn_input(identity_x);
    TORCH_CHECK(main_x.sizes() == identity_x.sizes(),
                "residual branch shapes must match");
    c10::cuda::CUDAGuard guard(main_x.device());

    const int channels = static_cast<int>(main_x.size(1));
    const int64_t spatial = main_x.size(2) * main_x.size(3);
    const int64_t m = main_x.size(0) * spatial;
    auto out = torch::empty_like(main_x);

    if (m > 0) {
        dual_bn_add_relu_kernel<<<
            channels, kThreads, 0,
            at::cuda::getCurrentCUDAStream(main_x.get_device())
        >>>(
            main_x.data_ptr<float>(),
            identity_x.data_ptr<float>(),
            main_weight.data_ptr<float>(),
            main_bias.data_ptr<float>(),
            main_running_mean.data_ptr<float>(),
            main_running_var.data_ptr<float>(),
            identity_weight.data_ptr<float>(),
            identity_bias.data_ptr<float>(),
            identity_running_mean.data_ptr<float>(),
            identity_running_var.data_ptr<float>(),
            out.data_ptr<float>(),
            channels, spatial, m,
            static_cast<float>(main_momentum),
            static_cast<float>(main_eps),
            main_use_batch_stats,
            main_update_running_stats,
            static_cast<float>(identity_momentum),
            static_cast<float>(identity_eps),
            identity_use_batch_stats,
            identity_update_running_stats
        );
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
            name="residual_single_cta_bn_fused",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


def _prepare_bn(bn):
    use_batch_stats = bn.training or not bn.track_running_stats
    update_running_stats = bn.training and bn.track_running_stats

    if update_running_stats:
        bn.num_batches_tracked.add_(1)
        if bn.momentum is None:
            momentum = 1.0 / float(bn.num_batches_tracked.item())
        else:
            momentum = float(bn.momentum)
    else:
        momentum = 0.0

    running_mean = bn.running_mean if bn.running_mean is not None else bn.weight
    running_var = bn.running_var if bn.running_var is not None else bn.weight

    return (
        running_mean,
        running_var,
        momentum,
        float(bn.eps),
        use_batch_stats,
        update_running_stats,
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
        ext = _get_fused_ext()

        identity_raw = self.downsample[0](x)

        out = self.conv1(x)
        bn1 = self.bn1
        rm1, rv1, mom1, eps1, batch1, update1 = _prepare_bn(bn1)
        out = ext.bn_relu(
            out, bn1.weight, bn1.bias, rm1, rv1,
            mom1, eps1, batch1, update1
        )

        out = self.conv2(out)

        main_bn = self.bn2
        identity_bn = self.downsample[1]
        rm2, rv2, mom2, eps2, batch2, update2 = _prepare_bn(main_bn)
        rmi, rvi, momi, epsi, batchi, updatei = _prepare_bn(identity_bn)

        return ext.dual_bn_add_relu(
            out, identity_raw,
            main_bn.weight, main_bn.bias, rm2, rv2,
            mom2, eps2, batch2, update2,
            identity_bn.weight, identity_bn.bias, rmi, rvi,
            momi, epsi, batchi, updatei
        )
