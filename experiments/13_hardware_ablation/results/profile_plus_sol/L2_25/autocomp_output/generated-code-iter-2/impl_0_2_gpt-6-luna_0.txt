import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int64_t total,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t groups,
    int64_t channels_per_group,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t spatial,
    int64_t k_per_group) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t k = idx % k_per_group;
    const int64_t s = (idx / k_per_group) % spatial;
    const int64_t g = (idx / (k_per_group * spatial)) % groups;
    const int64_t n = idx / (k_per_group * spatial * groups);

    const int64_t kernel_area = kernel_h * kernel_w;
    const int64_t ic = k / kernel_area;
    const int64_t rem = k - ic * kernel_area;
    const int64_t ky = rem / kernel_w;
    const int64_t kx = rem - ky * kernel_w;

    const int64_t oy = s / out_w;
    const int64_t ox = s - oy * out_w;
    const int64_t iy = oy * stride_h - pad_h + ky * dilation_h;
    const int64_t ix = ox * stride_w - pad_w + kx * dilation_w;

    float value = 0.0f;
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
        const int64_t input_channel = g * channels_per_group + ic;
        const int64_t input_offset =
            ((n * channels + input_channel) * height + iy) * width + ix;
        value = x[input_offset];
    }
    columns[idx] = value;
}

__global__ void fused_post_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int64_t spatial) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t n = idx / spatial;
    const int64_t s = idx - n * spatial;
    const int64_t base = n * channels * spatial + s;

    float min_value = conv[base] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
        const float value = conv[base + c * spatial] + bias[c];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }
    out[idx] = tanhf(tanhf(min_value));
}

torch::Tensor fused_conv_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                    weight.scalar_type() == torch::kFloat32 &&
                    bias.scalar_type() == torch::kFloat32,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1D bias");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                    bias.is_contiguous(),
                "input tensors must be contiguous");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                    dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t channels_per_group = weight.size(1);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(groups > 0 && channels == channels_per_group * groups,
                "input channels must match weight and groups");
    TORCH_CHECK(out_channels % groups == 0,
                "output channels must be divisible by groups");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias size must match output channels");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) /
            stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) /
            stride_w + 1;
    TORCH_CHECK(out_h >= 0 && out_w >= 0,
                "invalid convolution output dimensions");

    const int64_t spatial = out_h * out_w;
    const int64_t k_per_group =
        channels_per_group * kernel_h * kernel_w;
    auto conv = torch::empty({n, out_channels, out_h, out_w}, x.options());
    auto out = torch::empty({n, 1, out_h, out_w}, x.options());

    if (n == 0 || spatial == 0) {
        return out;
    }

    auto columns = torch::empty(
        {n, groups, spatial, k_per_group}, x.options());

    constexpr int threads = 256;
    const int64_t column_total = n * groups * spatial * k_per_group;
    const int column_blocks =
        static_cast<int>((column_total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<column_blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        column_total,
        channels,
        height,
        width,
        groups,
        channels_per_group,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        spatial,
        k_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int64_t out_channels_per_group = out_channels / groups;

    for (int64_t g = 0; g < groups; ++g) {
        const float* a =
            columns.data_ptr<float>() + g * spatial * k_per_group;
        const float* b =
            weight.data_ptr<float>() + g * out_channels_per_group * k_per_group;
        float* c =
            conv.data_ptr<float>() + g * out_channels_per_group * spatial;

        const cublasStatus_t status = cublasGemmStridedBatchedEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            static_cast<int>(spatial),
            static_cast<int>(out_channels_per_group),
            static_cast<int>(k_per_group),
            &alpha,
            a,
            CUDA_R_32F,
            static_cast<int>(k_per_group),
            static_cast<long long>(groups * spatial * k_per_group),
            b,
            CUDA_R_32F,
            static_cast<int>(k_per_group),
            0,
            &beta,
            c,
            CUDA_R_32F,
            static_cast<int>(spatial),
            static_cast<long long>(out_channels * spatial),
            static_cast<int>(n),
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                    "cuBLAS convolution GEMM failed");
    }

    const int64_t total = n * spatial;
    const int post_blocks =
        static_cast<int>((total + threads - 1) / threads);
    fused_post_kernel<<<post_blocks, threads, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        out_channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="inline_conv_tf32_fused_post_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_conv_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        stride_h, stride_w = conv.stride
        pad_h, pad_w = conv.padding
        dilation_h, dilation_w = conv.dilation
        return _get_fused_extension().fused_conv_post(
            x,
            conv.weight,
            conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            conv.groups,
        )
