import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cudnn_conv_cpp = r"""
#include <torch/extension.h>

torch::Tensor cudnn_conv2d_cuda(torch::Tensor x, torch::Tensor weight);
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cudnn_conv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>

#define CUDNN_CHECK(expr)                                                   \
    do {                                                                    \
        cudnnStatus_t status_ = (expr);                                     \
        TORCH_CHECK(status_ == CUDNN_STATUS_SUCCESS, #expr, ": ",          \
                    cudnnGetErrorString(status_));                          \
    } while (0)

torch::Tensor cudnn_conv2d_cuda(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight");
    TORCH_CHECK(x.size(1) == weight.size(1), "channel mismatch");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int c = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int out_c = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    cudnnHandle_t handle;
    cudnnTensorDescriptor_t x_desc, y_desc;
    cudnnFilterDescriptor_t weight_desc;
    cudnnConvolutionDescriptor_t conv_desc;

    CUDNN_CHECK(cudnnCreate(&handle));
    CUDNN_CHECK(cudnnSetStream(handle, at::cuda::getCurrentCUDAStream()));

    CUDNN_CHECK(cudnnCreateTensorDescriptor(&x_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&y_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&weight_desc));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));

    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(
        weight_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        out_c, c, kernel_h, kernel_w));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        conv_desc, 0, 0, 1, 1, 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));

    // Permit cuDNN to use TF32 Tensor Core math for FP32 inputs.
    CUDNN_CHECK(cudnnSetConvolutionMathType(
        conv_desc, CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));

    int out_n, out_channels, out_h, out_w;
    CUDNN_CHECK(cudnnGetConvolution2dForwardOutputDim(
        conv_desc, x_desc, weight_desc,
        &out_n, &out_channels, &out_h, &out_w));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        out_n, out_channels, out_h, out_w));

    cudnnConvolutionFwdAlgoPerf_t perf[8];
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
        handle, x_desc, weight_desc, conv_desc, y_desc,
        8, &returned, perf));

    int chosen = -1;
    const size_t workspace_limit = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    for (int i = 0; i < returned; ++i) {
        if (perf[i].status == CUDNN_STATUS_SUCCESS &&
            perf[i].memory <= workspace_limit) {
            chosen = i;
            if (perf[i].mathType == CUDNN_TENSOR_OP_MATH ||
                perf[i].mathType == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION) {
                break;
            }
        }
    }
    TORCH_CHECK(chosen >= 0, "cuDNN found no usable forward algorithm");

    CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, perf[chosen].mathType));

    size_t workspace_size = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        handle, x_desc, weight_desc, conv_desc, y_desc,
        perf[chosen].algo, &workspace_size));

    auto out = torch::empty(
        {out_n, out_channels, out_h, out_w}, x.options());

    torch::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_size > 0) {
        workspace = torch::empty(
            {static_cast<int64_t>(workspace_size)},
            x.options().dtype(torch::kUInt8));
        workspace_ptr = workspace.data_ptr();
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionForward(
        handle, &alpha,
        x_desc, x.data_ptr<float>(),
        weight_desc, weight.data_ptr<float>(),
        conv_desc, perf[chosen].algo,
        workspace_ptr, workspace_size,
        &beta, y_desc, out.data_ptr<float>()));

    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(weight_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(y_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc));
    CUDNN_CHECK(cudnnDestroy(handle));

    return out;
}

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t spatial_size,
    int channels) {
    int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= total_positions) {
        return;
    }

    int64_t batch = q / spatial_size;
    int64_t spatial = q - batch * spatial_size;
    int64_t batch_offset = batch * channels * spatial_size;

    float min_value = conv[batch_offset + spatial] + bias[0];
    for (int c = 1; c < channels; ++c) {
        float value = conv[batch_offset +
                           static_cast<int64_t>(c) * spatial_size + spatial] +
                      bias[c];
        min_value = value < min_value ? value : min_value;
    }

    out[q] = tanhf(tanhf(min_value));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto out = torch::empty({batch, 1, height, width}, conv.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        spatial_size,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_cudnn_ops = load_inline(
    name="cudnn_tf32_conv_fused_post",
    cpp_sources=_cudnn_conv_cpp,
    cuda_sources=_cudnn_conv_cuda,
    functions=["cudnn_conv2d_cuda", "fused_min_tanh_cuda"],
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
        conv = _cudnn_ops.cudnn_conv2d_cuda(x, self.conv.weight)
        return _cudnn_ops.fused_min_tanh_cuda(conv, self.conv.bias)


def get_inputs():
    batch_size = 128
    in_channels = 16
    height = width = 256
    return [torch.rand(batch_size, in_channels, height, width, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
