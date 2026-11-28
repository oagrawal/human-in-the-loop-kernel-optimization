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
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_top,
    int64_t pad_left,
    int64_t out_h,
    int64_t out_w,
    int64_t groups);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t total,
    int64_t cin,
    int64_t height,
    int64_t width,
    int64_t out_w,
    int64_t plane,
    int64_t m_count,
    int64_t in_per_group,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t k_count,
    int64_t stride_h,
    int64_t stride_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_top,
    int64_t pad_left) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t group = idx / (k_count * m_count);
    const int64_t rem = idx - group * k_count * m_count;
    const int64_t m = rem / k_count;
    const int64_t k = rem - m * k_count;

    const int64_t n = m / plane;
    const int64_t spatial = m - n * plane;
    const int64_t oh = spatial / out_w;
    const int64_t ow = spatial - oh * out_w;

    const int64_t kernel_area = kernel_h * kernel_w;
    const int64_t ic = k / kernel_area;
    const int64_t kernel_rem = k - ic * kernel_area;
    const int64_t kh = kernel_rem / kernel_w;
    const int64_t kw = kernel_rem - kh * kernel_w;

    const int64_t ih = oh * stride_h - pad_top + kh * dilation_h;
    const int64_t iw = ow * stride_w - pad_left + kw * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
        const int64_t channel = group * in_per_group + ic;
        value = x[((n * cin + channel) * height + ih) * width + iw];
    }

    // Column-major [M, K], equivalent to row-major [K, M].
    col[group * k_count * m_count + m + k * m_count] = value;
}

__global__ void post_kernel(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t m_count,
    int64_t out_channels,
    int64_t out_per_group) {
    const int64_t m =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= m_count) {
        return;
    }

    float min_value = gemm_out[m] + bias[0];
    for (int64_t c = 1; c < out_channels; ++c) {
        const int64_t group = c / out_per_group;
        const int64_t local_c = c - group * out_per_group;
        const float value =
            gemm_out[group * out_per_group * m_count + local_c * m_count + m]
            + bias[c];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }

    out[m] = tanhf(tanhf(min_value));
}

torch::Tensor fused_conv_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t pad_top,
    int64_t pad_left,
    int64_t out_h,
    int64_t out_w,
    int64_t groups) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and one-dimensional bias");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t cin = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t in_per_group = weight.size(1);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(groups > 0 && cin == in_per_group * groups,
                "input channels must match weight and groups");
    TORCH_CHECK(out_channels % groups == 0,
                "output channels must be divisible by groups");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias size must match output channels");

    const int64_t out_per_group = out_channels / groups;
    const int64_t k_count = in_per_group * kernel_h * kernel_w;
    const int64_t plane = out_h * out_w;
    const int64_t m_count = n * plane;

    TORCH_CHECK(m_count > 0 && k_count > 0, "convolution output must be nonempty");

    auto col = torch::empty({groups, k_count, m_count}, x.options());
    auto gemm_out = torch::empty({groups, out_per_group, m_count}, x.options());
    auto out = torch::empty({n, 1, out_h, out_w}, x.options());

    constexpr int threads = 256;
    const int64_t col_total = groups * k_count * m_count;
    const int col_blocks = static_cast<int>((col_total + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<col_blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        col.data_ptr<float>(),
        col_total,
        cin,
        height,
        width,
        out_w,
        plane,
        m_count,
        in_per_group,
        kernel_h,
        kernel_w,
        k_count,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_top,
        pad_left);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // col is column-major [M, K], weight is column-major [K, O],
    // and gemm_out is column-major [M, O].
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
        const cublasStatus_t status = cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(m_count),
            static_cast<int>(out_per_group),
            static_cast<int>(k_count),
            &alpha,
            col.data_ptr<float>() + g * k_count * m_count,
            CUDA_R_32F,
            static_cast<int>(m_count),
            weight.data_ptr<float>() + g * out_per_group * k_count,
            CUDA_R_32F,
            static_cast<int>(k_count),
            &beta,
            gemm_out.data_ptr<float>() + g * out_per_group * m_count,
            CUDA_R_32F,
            static_cast<int>(m_count),
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed");
    }

    const int post_blocks = static_cast<int>((m_count + threads - 1) / threads);
    post_kernel<<<post_blocks, threads, 0, stream>>>(
        gemm_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        m_count,
        out_channels,
        out_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="inline_tf32_conv_post_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_conv_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


def _pair(value):
    if isinstance(value, int):
        return value, value
    return int(value[0]), int(value[1])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        x = x.contiguous()
        weight = conv.weight.contiguous()
        bias = conv.bias.contiguous()

        stride_h, stride_w = _pair(conv.stride)
        dilation_h, dilation_w = _pair(conv.dilation)
        kernel_h, kernel_w = _pair(conv.kernel_size)

        if isinstance(conv.padding, str):
            if conv.padding == "valid":
                pad_top = pad_left = 0
                out_h = (
                    x.shape[2] - dilation_h * (kernel_h - 1) - 1
                ) // stride_h + 1
                out_w = (
                    x.shape[3] - dilation_w * (kernel_w - 1) - 1
                ) // stride_w + 1
            else:  # "same"
                out_h = (x.shape[2] + stride_h - 1) // stride_h
                out_w = (x.shape[3] + stride_w - 1) // stride_w
                total_pad_h = max(
                    (out_h - 1) * stride_h
                    + dilation_h * (kernel_h - 1) + 1 - x.shape[2],
                    0,
                )
                total_pad_w = max(
                    (out_w - 1) * stride_w
                    + dilation_w * (kernel_w - 1) + 1 - x.shape[3],
                    0,
                )
                pad_top = total_pad_h // 2
                pad_left = total_pad_w // 2
        else:
            pad_h, pad_w = _pair(conv.padding)
            pad_top, pad_left = pad_h, pad_w
            out_h = (
                x.shape[2] + 2 * pad_h
                - dilation_h * (kernel_h - 1) - 1
            ) // stride_h + 1
            out_w = (
                x.shape[3] + 2 * pad_w
                - dilation_w * (kernel_w - 1) - 1
            ) // stride_w + 1

        return _get_fused_extension().fused_conv_post(
            x,
            weight,
            bias,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            pad_top,
            pad_left,
            out_h,
            out_w,
            conv.groups,
        )
