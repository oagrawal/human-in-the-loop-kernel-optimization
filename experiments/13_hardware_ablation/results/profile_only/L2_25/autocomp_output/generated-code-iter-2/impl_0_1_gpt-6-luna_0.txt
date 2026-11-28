import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv_min_tanh", &conv_min_tanh,
          "FP32 im2col/GEMM convolution followed by bias, min, and tanh");
}
"""


_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>


__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int64_t total,
    int64_t K,
    int64_t output_hw,
    int C,
    int H,
    int W,
    int OH,
    int OW,
    int KH,
    int KW,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x
                      + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t m = idx / K;
    const int k = static_cast<int>(idx - m * K);

    const int64_t n = m / output_hw;
    const int out_pos = static_cast<int>(m - n * output_hw);
    const int oh = out_pos / OW;
    const int ow = out_pos - oh * OW;

    const int kernel_hw = KH * KW;
    const int c = k / kernel_hw;
    const int kernel_pos = k - c * kernel_hw;
    const int kh = kernel_pos / KW;
    const int kw = kernel_pos - kh * KW;

    const int64_t ih = static_cast<int64_t>(oh) * stride_h - pad_h
                     + static_cast<int64_t>(kh) * dilation_h;
    const int64_t iw = static_cast<int64_t>(ow) * stride_w - pad_w
                     + static_cast<int64_t>(kw) * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        const int64_t input_offset =
            ((n * C + c) * H + ih) * W + iw;
        value = x[input_offset];
    }
    columns[idx] = value;
}


__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_pixels,
    int channels)
{
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x
                    + threadIdx.x;
    if (m >= total_pixels) {
        return;
    }

    const int64_t base = m * channels;
    float v = conv[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        v = fminf(v, conv[base + c] + bias[c]);
    }

    v = tanhf(v);
    v = tanhf(v);
    out[m] = v;
}


static inline int64_t floor_div_int64(int64_t a, int64_t b) {
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}


torch::Tensor conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "Expected float32 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "Expected NCHW input and OIHW weights");
    TORCH_CHECK(weight.device() == x.device() && bias.device() == x.device(),
                "All inputs must be on the same CUDA device");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "Stride and dilation must be positive");
    TORCH_CHECK(pad_h >= 0 && pad_w >= 0,
                "Padding must be nonnegative");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t N = x.size(0);
    const int64_t C64 = x.size(1);
    const int64_t H64 = x.size(2);
    const int64_t W64 = x.size(3);
    const int64_t Cout64 = weight.size(0);
    const int64_t Kh64 = weight.size(2);
    const int64_t Kw64 = weight.size(3);

    TORCH_CHECK(C64 > 0 && H64 > 0 && W64 > 0 &&
                Cout64 > 0 && Kh64 > 0 && Kw64 > 0,
                "Input and convolution dimensions must be positive");
    TORCH_CHECK(weight.size(1) == C64,
                "Expected groups=1 convolution");
    TORCH_CHECK(bias.numel() == Cout64,
                "Bias size must match output channels");
    TORCH_CHECK(C64 <= INT_MAX && H64 <= INT_MAX && W64 <= INT_MAX &&
                Cout64 <= INT_MAX && Kh64 <= INT_MAX && Kw64 <= INT_MAX,
                "Convolution dimensions exceed supported integer limits");

    const int C = static_cast<int>(C64);
    const int H = static_cast<int>(H64);
    const int W = static_cast<int>(W64);
    const int Cout = static_cast<int>(Cout64);
    const int Kh = static_cast<int>(Kh64);
    const int Kw = static_cast<int>(Kw64);

    const int64_t numer_h =
        H64 + 2LL * pad_h - static_cast<int64_t>(dilation_h) * (Kh64 - 1) - 1;
    const int64_t numer_w =
        W64 + 2LL * pad_w - static_cast<int64_t>(dilation_w) * (Kw64 - 1) - 1;
    const int64_t OH = floor_div_int64(numer_h, stride_h) + 1;
    const int64_t OW = floor_div_int64(numer_w, stride_w) + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "Invalid convolution output size");
    TORCH_CHECK(OH <= INT_MAX && OW <= INT_MAX,
                "Convolution output dimensions exceed supported limits");

    const int64_t output_hw = OH * OW;
    const int64_t M = N * output_hw;
    const int64_t K = C64 * Kh64 * Kw64;
    TORCH_CHECK(M <= INT_MAX && K <= INT_MAX,
                "Convolution dimensions exceed cuBLAS integer limits");

    auto out = torch::empty({N, 1, OH, OW}, x.options());
    if (M == 0) {
        return out;
    }

    const int64_t im2col_total = M * K;
    constexpr int threads = 256;
    const int64_t im2col_blocks = (im2col_total + threads - 1) / threads;
    TORCH_CHECK(im2col_blocks <= INT_MAX,
                "im2col grid exceeds CUDA grid limits");

    auto columns = torch::empty({M, K}, x.options());
    auto conv_nhwc = torch::empty({M, Cout64}, x.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<static_cast<unsigned int>(im2col_blocks),
                    threads, 0, stream>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        im2col_total,
        K,
        output_hw,
        C, H, W,
        static_cast<int>(OH), static_cast<int>(OW),
        Kh, Kw,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t gemm_status = cublasSgemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        Cout,
        static_cast<int>(M),
        static_cast<int>(K),
        &alpha,
        weight.data_ptr<float>(),
        static_cast<int>(K),
        columns.data_ptr<float>(),
        static_cast<int>(K),
        &beta,
        conv_nhwc.data_ptr<float>(),
        Cout);
    TORCH_CHECK(gemm_status == CUBLAS_STATUS_SUCCESS,
                "cublasSgemm failed");

    const int64_t post_blocks = (M + threads - 1) / threads;
    fused_min_tanh_nhwc_kernel<<<
        static_cast<unsigned int>(post_blocks), threads, 0, stream>>>(
        conv_nhwc.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        M,
        Cout);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_cuda_ops = load_inline(
    name="inline_im2col_conv_min_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    @staticmethod
    def _pair(value):
        return value if isinstance(value, tuple) else (value, value)

    def forward(self, x):
        stride_h, stride_w = self._pair(self.conv.stride)
        pad_h, pad_w = self._pair(self.conv.padding)
        dilation_h, dilation_w = self._pair(self.conv.dilation)

        return _cuda_ops.conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )
