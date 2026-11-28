import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv_im2col(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dilation_h, int64_t dilation_w);

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cmath>


// Write im2col in [N, K, P] order, where K=C*KH*KW and P=OH*OW.
__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ cols,
    int64_t count,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t plane,
    int64_t reduction) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const int64_t p = idx % plane;
    const int64_t k = (idx / plane) % reduction;
    const int64_t n = idx / (plane * reduction);

    const int64_t ox = p % out_w;
    const int64_t oy = p / out_w;
    const int64_t kx = k % kernel_w;
    const int64_t ky = (k / kernel_w) % kernel_h;
    const int64_t c = k / (kernel_h * kernel_w);

    const int64_t ix = ox * stride_w - pad_w + kx * dilation_w;
    const int64_t iy = oy * stride_h - pad_h + ky * dilation_h;

    float value = 0.0f;
    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
        const int64_t input_offset =
            ((n * channels + c) * height + iy) * width + ix;
        value = x[input_offset];
    }
    cols[idx] = value;
}


torch::Tensor conv_im2col(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dilation_h, int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(),
                "x and weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32,
                "x and weight must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "x and weight must be contiguous");
    TORCH_CHECK(x.device() == weight.device(),
                "x and weight must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(weight.size(1) == channels,
                "grouped convolution is not supported");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0,
                "invalid convolution output dimensions");

    const int64_t plane = out_h * out_w;
    const int64_t reduction = channels * kernel_h * kernel_w;
    TORCH_CHECK(n <= INT_MAX && plane <= INT_MAX &&
                reduction <= INT_MAX && out_channels <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    auto out = torch::empty({n, out_channels, out_h, out_w}, x.options());
    auto cols = torch::empty({n, reduction, plane}, x.options());

    const int64_t col_count = n * reduction * plane;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((col_count + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), cols.data_ptr<float>(), col_count,
        channels, height, width, out_h, out_w, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        plane, reduction);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Interpret the row-major buffers as column-major matrices:
    // cols: [P,K], weight: [K,O], output: [P,O].
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmStridedBatchedEx(
        at::cuda::getCurrentCUDABlasHandle(),
        CUBLAS_OP_N, CUBLAS_OP_N,
        static_cast<int>(plane),
        static_cast<int>(out_channels),
        static_cast<int>(reduction),
        &alpha,
        cols.data_ptr<float>(), CUDA_R_32F,
        static_cast<int>(plane), reduction * plane,
        weight.data_ptr<float>(), CUDA_R_32F,
        static_cast<int>(reduction), 0,
        &beta,
        out.data_ptr<float>(), CUDA_R_32F,
        static_cast<int>(plane), out_channels * plane,
        static_cast<int>(n),
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS convolution GEMM failed with status ",
                static_cast<int>(status));

    return out;
}


__global__ void fused_post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int64_t plane) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t n = idx / plane;
    const int64_t spatial_idx = idx - n * plane;
    const int64_t base = n * channels * plane + spatial_idx;

    float min_value = x[base] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
        const float value = x[base + c * plane] + bias[c];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }
    out[idx] = tanhf(tanhf(min_value));
}


torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(),
                "x and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "x and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && bias.dim() == 1,
                "invalid input dimensions");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous(),
                "x and bias must be contiguous");
    TORCH_CHECK(x.device() == bias.device(),
                "x and bias must be on the same device");
    TORCH_CHECK(x.size(1) == bias.size(0),
                "bias size must match channels");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t plane = x.size(2) * x.size(3);
    const int64_t total = n * plane;

    auto out = torch::empty({n, 1, x.size(2), x.size(3)}, x.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_post_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        total, channels, plane);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_bias_min_tanh_im2col_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["conv_im2col", "fused_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublas"],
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
        ext = _get_fused_extension()
        x = x.contiguous()

        y = ext.conv_im2col(
            x,
            conv.weight.contiguous(),
            conv.stride[0], conv.stride[1],
            conv.padding[0], conv.padding[1],
            conv.dilation[0], conv.dilation[1],
        )
        return ext.fused_post(y, conv.bias.contiguous())
