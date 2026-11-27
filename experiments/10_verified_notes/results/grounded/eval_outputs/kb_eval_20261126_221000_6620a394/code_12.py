import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <cstdint>

void launch_fused_postprocess(
    const float* raw,
    const float* bias,
    float* out,
    int64_t total,
    int64_t spatial,
    int channels,
    cudaStream_t stream);

#define CUDNN_CHECK(call)                                                \
    do {                                                                 \
        cudnnStatus_t status_ = (call);                                  \
        TORCH_CHECK(status_ == CUDNN_STATUS_SUCCESS,                     \
                    "cuDNN error: ", cudnnGetErrorString(status_));       \
    } while (0)

torch::Tensor fused_winograd_postprocess_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "input, weight, and bias must be CUDA tensors");
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device(),
                "input, weight, and bias must be on the same device");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "this implementation expects float32 tensors");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "this implementation expects contiguous tensors");
    TORCH_CHECK(weight.size(2) == 3 && weight.size(3) == 3,
                "Winograd path is specialized for 3x3 filters");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t n = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int channels_out = static_cast<int>(weight.size(0));

    // Matches Conv2d's default stride=1, padding=0, dilation=1.
    const int64_t out_h = h - 2;
    const int64_t out_w = w - 2;
    const int64_t spatial = out_h * out_w;
    const int64_t total = n * spatial;

    auto raw = torch::empty(
        {n, channels_out, out_h, out_w}, input.options());

    static thread_local cudnnHandle_t handle = []() {
        cudnnHandle_t hnd;
        CUDNN_CHECK(cudnnCreate(&hnd));
        return hnd;
    }();

    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    CUDNN_CHECK(cudnnSetStream(handle, stream));

    cudnnTensorDescriptor_t input_desc;
    cudnnFilterDescriptor_t filter_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    cudnnTensorDescriptor_t output_desc;

    CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_desc));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc));

    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        static_cast<int>(n), static_cast<int>(in_channels),
        static_cast<int>(h), static_cast<int>(w)));

    CUDNN_CHECK(cudnnSetFilter4dDescriptor(
        filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        channels_out, static_cast<int>(weight.size(1)), 3, 3));

    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        conv_desc,
        0, 0,  // padding
        1, 1,  // stride
        1, 1,  // dilation
        CUDNN_CROSS_CORRELATION,
        CUDNN_DATA_FLOAT));
    CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, CUDNN_DEFAULT_MATH));

    int out_n, out_c, out_height, out_width;
    CUDNN_CHECK(cudnnGetConvolution2dForwardOutputDim(
        conv_desc, input_desc, filter_desc,
        &out_n, &out_c, &out_height, &out_width));
    TORCH_CHECK(out_n == n && out_c == channels_out &&
                out_height == out_h && out_width == out_w,
                "unexpected cuDNN convolution output shape");

    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        out_n, out_c, out_height, out_width));

    // Explicitly select Winograd non-fused; there is no algorithm fallback.
    const cudnnConvolutionFwdAlgo_t algo =
        CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;

    size_t workspace_bytes = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        handle, input_desc, filter_desc, conv_desc, output_desc,
        algo, &workspace_bytes));

    auto workspace = torch::empty(
        {static_cast<int64_t>(workspace_bytes)},
        input.options().dtype(torch::kUInt8));
    void* workspace_ptr =
        workspace_bytes ? static_cast<void*>(workspace.data_ptr()) : nullptr;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionForward(
        handle,
        &alpha,
        input_desc, input.data_ptr<float>(),
        filter_desc, weight.data_ptr<float>(),
        conv_desc, algo,
        workspace_ptr, workspace_bytes,
        &beta,
        output_desc, raw.data_ptr<float>()));

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(input_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(filter_desc));
    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(output_desc));

    auto result = torch::empty({n, 1, out_h, out_w}, input.options());
    launch_fused_postprocess(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        result.data_ptr<float>(),
        total,
        spatial,
        channels_out,
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return result;
}
"""

_cuda_source = r"""
#include <cuda_runtime.h>
#include <cstdint>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t batch = idx / spatial;
    const int64_t pos = idx - batch * spatial;
    const int64_t base = batch * channels * spatial + pos;

    float minimum = raw[base] + bias[0];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value =
            raw[base + static_cast<int64_t>(c) * spatial] + bias[c];
        minimum = fminf(minimum, value);
    }

    out[idx] = tanhf(tanhf(minimum));
}

void launch_fused_postprocess(
    const float* raw,
    const float* bias,
    float* out,
    int64_t total,
    int64_t spatial,
    int channels,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_postprocess_kernel<<<blocks, threads, 0, stream>>>(
        raw, bias, out, total, spatial, channels);
}
"""

_winograd_module = load_inline(
    name="winograd_fused_postprocess",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_winograd_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcudnn"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _winograd_module.fused_winograd_postprocess_cuda(
            x, self.conv.weight, self.conv.bias
        )


def get_inputs():
    return [torch.rand(128, 16, 256, 256, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
