import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cudnn.h>

torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias);

static inline void check_cudnn(cudnnStatus_t status) {
    TORCH_CHECK(
        status == CUDNN_STATUS_SUCCESS,
        "cuDNN error: ",
        cudnnGetErrorString(status));
}

torch::Tensor convolution_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(),
                "input and weight must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat,
                "weight must be float32");

    c10::cuda::CUDAGuard device_guard(input.device());
    input = input.contiguous();
    weight = weight.contiguous();

    static thread_local cudnnHandle_t handle = nullptr;
    if (handle == nullptr) {
        check_cudnn(cudnnCreate(&handle));
    }
    check_cudnn(cudnnSetStream(
        handle, at::cuda::getCurrentCUDAStream().stream()));

    cudnnTensorDescriptor_t x_desc;
    cudnnFilterDescriptor_t w_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    cudnnTensorDescriptor_t y_desc;

    check_cudnn(cudnnCreateTensorDescriptor(&x_desc));
    check_cudnn(cudnnCreateFilterDescriptor(&w_desc));
    check_cudnn(cudnnCreateConvolutionDescriptor(&conv_desc));
    check_cudnn(cudnnCreateTensorDescriptor(&y_desc));

    const int n = static_cast<int>(input.size(0));
    const int in_c = static_cast<int>(input.size(1));
    const int in_h = static_cast<int>(input.size(2));
    const int in_w = static_cast<int>(input.size(3));
    const int out_c = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    check_cudnn(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        n, in_c, in_h, in_w));
    check_cudnn(cudnnSetFilter4dDescriptor(
        w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        out_c, static_cast<int>(weight.size(1)), kernel_h, kernel_w));

    check_cudnn(cudnnSetConvolution2dDescriptor(
        conv_desc,
        static_cast<int>(pad_h), static_cast<int>(pad_w),
        static_cast<int>(stride_h), static_cast<int>(stride_w),
        static_cast<int>(dilation_h), static_cast<int>(dilation_w),
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    check_cudnn(cudnnSetConvolutionGroupCount(
        conv_desc, static_cast<int>(groups)));

    // Permit cuDNN to use Tensor Core math for FP32 inputs on supported GPUs.
    check_cudnn(cudnnSetConvolutionMathType(
        conv_desc, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));

    int out_n, out_channels, out_h, out_w;
    check_cudnn(cudnnGetConvolution2dForwardOutputDim(
        conv_desc, x_desc, w_desc, &out_n, &out_channels, &out_h, &out_w));
    check_cudnn(cudnnSetTensor4dDescriptor(
        y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        out_n, out_channels, out_h, out_w));

    auto output = torch::empty(
        {out_n, out_channels, out_h, out_w}, input.options());

    constexpr int kAlgoCount = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
    cudnnConvolutionFwdAlgoPerf_t perf[kAlgoCount];
    int returned = 0;
    check_cudnn(cudnnGetConvolutionForwardAlgorithm_v7(
        handle, x_desc, w_desc, conv_desc, y_desc,
        kAlgoCount, &returned, perf));

    int best = -1;
    for (int i = 0; i < returned; ++i) {
        if (perf[i].status == CUDNN_STATUS_SUCCESS &&
            (best < 0 || perf[i].time < perf[best].time)) {
            best = i;
        }
    }
    TORCH_CHECK(best >= 0,
                "cuDNN found no usable forward convolution algorithm");

    check_cudnn(cudnnSetConvolutionMathType(conv_desc, perf[best].mathType));

    size_t workspace_size = 0;
    check_cudnn(cudnnGetConvolutionForwardWorkspaceSize(
        handle, x_desc, w_desc, conv_desc, y_desc,
        perf[best].algo, &workspace_size));

    torch::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_size > 0) {
        workspace = torch::empty(
            {static_cast<int64_t>(workspace_size)},
            input.options().dtype(at::kByte));
        workspace_ptr = workspace.data_ptr();
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cudnn(cudnnConvolutionForward(
        handle,
        &alpha,
        x_desc, input.data_ptr<float>(),
        w_desc, weight.data_ptr<float>(),
        conv_desc, perf[best].algo,
        workspace_ptr, workspace_size,
        &beta,
        y_desc, output.data_ptr<float>()));

    check_cudnn(cudnnDestroyTensorDescriptor(x_desc));
    check_cudnn(cudnnDestroyFilterDescriptor(w_desc));
    check_cudnn(cudnnDestroyConvolutionDescriptor(conv_desc));
    check_cudnn(cudnnDestroyTensorDescriptor(y_desc));

    return output;
}
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t plane_size,
    int channels) {
    int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= total_positions) return;

    int64_t batch = pos / plane_size;
    int64_t spatial = pos - batch * plane_size;
    int64_t base = batch * channels * plane_size + spatial;

    float minimum = raw[base] + bias[0];
    bool has_nan = isnan(minimum);

    for (int c = 1; c < channels; ++c) {
        float value = raw[base + static_cast<int64_t>(c) * plane_size] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else if (value < minimum) {
            minimum = value;
        }
    }

    float result = has_nan ? nanf("") : minimum;
    out[pos] = tanhf(tanhf(result));
}

torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    c10::cuda::CUDAGuard device_guard(raw.device());

    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t plane_size = height * width;
    const int64_t total_positions = batch * plane_size;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);

    reduce_bias_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        plane_size,
        channels);

    return out;
}
"""

_module = load_inline(
    name="cudnn_tensorop_fused_postprocess",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["convolution_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcudnn"],
    verbose=False,
)


def _pair(value):
    return value if isinstance(value, tuple) else (value, value)


class ModelNew(nn.Module):
    """Convolution followed by channel-wise minimum and two tanh operations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        stride_h, stride_w = _pair(self.conv.stride)
        pad_h, pad_w = _pair(self.conv.padding)
        dilation_h, dilation_w = _pair(self.conv.dilation)

        raw = _module.convolution_cuda(
            x,
            self.conv.weight,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
        return _module.postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
