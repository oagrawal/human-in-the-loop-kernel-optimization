import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor conv_bias_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor conv_bias_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(),
                "x, weight, and bias must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected x [N,C,H,W], weight [O,C,KH,KW], bias [O]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(weight.size(1) == x.size(1),
                "grouped convolution is not supported");
    TORCH_CHECK(bias.size(0) == weight.size(0),
                "bias size must equal output channels");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    return conv_bias_min_tanh_cuda(
        x, weight, bias,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int64_t total,
    int64_t positions,
    int64_t spatial,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t out_w,
    int64_t kh_size,
    int64_t kw_size,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // columns is row-major [reduction, positions].
    const int64_t k = idx / positions;
    const int64_t p = idx - k * positions;

    const int64_t n = p / spatial;
    const int64_t s = p - n * spatial;
    const int64_t oh = s / out_w;
    const int64_t ow = s - oh * out_w;

    const int64_t kernel_area = kh_size * kw_size;
    const int64_t c = k / kernel_area;
    const int64_t rem = k - c * kernel_area;
    const int64_t kh = rem / kw_size;
    const int64_t kw = rem - kh * kw_size;

    const int64_t ih = oh * stride_h - pad_h + kh * dilation_h;
    const int64_t iw = ow * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
        const int64_t input_offset =
            ((n * channels + c) * height + ih) * width + iw;
        value = x[input_offset];
    }
    columns[k * positions + p] = value;
}

__global__ void bias_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t positions,
    int channels) {
    const int64_t p =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= positions) return;

    float minimum = conv[p] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            conv[static_cast<int64_t>(c) * positions + p] + bias[c];
        if (isnan(value)) {
            minimum = value;
            break;
        }
        if (value < minimum) minimum = value;
    }

    out[p] = tanhf(tanhf(minimum));
}

torch::Tensor conv_bias_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    at::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t in_channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kh - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kw - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "convolution output dimensions must be positive");

    const int64_t spatial = out_h * out_w;
    const int64_t positions = n * spatial;
    const int64_t reduction = in_channels * kh * kw;

    TORCH_CHECK(positions <= INT_MAX && out_channels <= INT_MAX &&
                reduction <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    auto columns = torch::empty({reduction, positions}, x.options());
    auto conv = torch::empty({out_channels, positions}, x.options());
    auto out = torch::empty({n, 1, out_h, out_w}, x.options());

    constexpr int threads = 256;
    const int64_t column_elements = reduction * positions;
    const int column_blocks =
        static_cast<int>((column_elements + threads - 1) / threads);

    im2col_kernel<<<column_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        column_elements,
        positions,
        spatial,
        in_channels,
        height,
        width,
        out_w,
        kh,
        kw,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Row-major [K,P], [O,K], and [O,P] are viewed as
    // column-major [P,K], [K,O], and [P,O] for this GEMM.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasSgemm(
        at::cuda::getCurrentCUDABlasHandle(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(positions),
        static_cast<int>(out_channels),
        static_cast<int>(reduction),
        &alpha,
        columns.data_ptr<float>(),
        static_cast<int>(positions),
        weight.data_ptr<float>(),
        static_cast<int>(reduction),
        &beta,
        conv.data_ptr<float>(),
        static_cast<int>(positions));
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS convolution GEMM failed: ", static_cast<int>(status));

    const int output_blocks =
        static_cast<int>((positions + threads - 1) / threads);
    bias_min_tanh_kernel<<<output_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        positions,
        static_cast<int>(out_channels));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_ops = load_inline(
    name="inline_conv_bias_min_double_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_bias_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_ops.conv_bias_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
