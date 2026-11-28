import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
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

_fused_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float min_propagate_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return a < b ? a : b;
}

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t in_channels,
    int64_t in_height,
    int64_t in_width,
    int64_t out_channels,
    int64_t out_height,
    int64_t out_width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {

    __shared__ float partial_min[256];

    const int tid = threadIdx.x;
    const int64_t out_spatial = out_height * out_width;
    const int64_t position = static_cast<int64_t>(blockIdx.x);
    const int64_t n = position / out_spatial;
    const int64_t spatial = position - n * out_spatial;
    const int64_t out_y = spatial / out_width;
    const int64_t out_x = spatial - out_y * out_width;

    const int64_t in_per_group = in_channels / groups;
    const int64_t out_per_group = out_channels / groups;
    float thread_min = CUDART_INF_F;

    for (int64_t oc = tid; oc < out_channels; oc += blockDim.x) {
        const int64_t group = oc / out_per_group;
        float acc = bias ? bias[oc] : 0.0f;

        for (int64_t icg = 0; icg < in_per_group; ++icg) {
            const int64_t ic = group * in_per_group + icg;

            for (int64_t ky = 0; ky < kernel_h; ++ky) {
                const int64_t iy = out_y * stride_h - pad_h + ky * dilation_h;
                if (iy < 0 || iy >= in_height) continue;

                for (int64_t kx = 0; kx < kernel_w; ++kx) {
                    const int64_t ix = out_x * stride_w - pad_w + kx * dilation_w;
                    if (ix < 0 || ix >= in_width) continue;

                    const int64_t input_idx =
                        ((n * in_channels + ic) * in_height + iy) * in_width + ix;
                    const int64_t weight_idx =
                        ((oc * in_per_group + icg) * kernel_h + ky) * kernel_w + kx;
                    acc = fmaf(input[input_idx], weight[weight_idx], acc);
                }
            }
        }

        thread_min = min_propagate_nan(thread_min, acc);
    }

    partial_min[tid] = thread_min;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            partial_min[tid] =
                min_propagate_nan(partial_min[tid], partial_min[tid + offset]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[position] = tanhf(tanhf(partial_min[0]));
    }
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "input and weight must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4, "expected 4D input and weight");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "input and weight must be contiguous");
    TORCH_CHECK(groups > 0, "groups must be positive");
    TORCH_CHECK(stride_h > 0 && stride_w > 0, "strides must be positive");
    TORCH_CHECK(dilation_h > 0 && dilation_w > 0, "dilations must be positive");

    const int64_t batch = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t in_height = input.size(2);
    const int64_t in_width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(in_channels % groups == 0 && out_channels % groups == 0,
                "channels must be divisible by groups");
    TORCH_CHECK(weight.size(1) == in_channels / groups,
                "weight has an incompatible input-channel dimension");
    TORCH_CHECK(!bias.numel() ||
                (bias.is_cuda() && bias.scalar_type() == torch::kFloat32 &&
                 bias.numel() == out_channels),
                "bias must be empty or a CUDA float32 tensor with one value per output channel");

    const int64_t out_height =
        (in_height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_width =
        (in_width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_height > 0 && out_width > 0, "convolution output is empty");

    auto output = torch::empty({batch, 1, out_height, out_width}, input.options());
    const int64_t total_positions = batch * out_height * out_width;

    if (total_positions > 0) {
        const float* bias_ptr = bias.numel() ? bias.data_ptr<float>() : nullptr;
        constexpr int threads = 256;
        fused_conv_min_tanh_kernel<<<
            static_cast<unsigned int>(total_positions),
            threads,
            0,
            at::cuda::getCurrentCUDAStream()>>>(
                input.data_ptr<float>(),
                weight.data_ptr<float>(),
                bias_ptr,
                output.data_ptr<float>(),
                in_channels,
                in_height,
                in_width,
                out_channels,
                out_height,
                out_width,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                groups);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_fused_module = load_inline(
    name="fused_conv_min_tanh_module",
    cpp_sources=_fused_cpp,
    cuda_sources=_fused_cuda,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        conv = self.conv
        bias = (
            conv.bias.contiguous()
            if conv.bias is not None
            else torch.empty(0, device=x.device, dtype=x.dtype)
        )
        return _fused_module.fused_conv_min_tanh_cuda(
            x,
            conv.weight.contiguous(),
            bias,
            int(conv.stride[0]),
            int(conv.stride[1]),
            int(conv.padding[0]),
            int(conv.padding[1]),
            int(conv.dilation[0]),
            int(conv.dilation[1]),
            int(conv.groups),
        )
