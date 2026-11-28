import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh(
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

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

struct ConvParams {
    int64_t n, cin, hin, win;
    int64_t cout, cin_per_group, kh, kw;
    int64_t out_h, out_w, out_per_group;
    int64_t stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w;
    int64_t xs[4], ws[4], bias_stride;
};

template <int WARPS>
__global__ void conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    ConvParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t pixel = static_cast<int64_t>(blockIdx.x);
    const int64_t n = static_cast<int64_t>(blockIdx.y);

    if (pixel >= p.out_h * p.out_w || n >= p.n) {
        return;
    }

    const int64_t oy = pixel / p.out_w;
    const int64_t ox = pixel - oy * p.out_w;
    const int64_t reduction_size = p.cin_per_group * p.kh * p.kw;

    float channel_min = INFINITY;

    // Each warp computes output channels in parallel. Lanes within a warp
    // cooperate over the implicit-GEMM reduction dimension.
    for (int64_t oc = warp; oc < p.cout; oc += WARPS) {
        const int64_t group = oc / p.out_per_group;
        float acc = 0.0f;

        for (int64_t k = lane; k < reduction_size; k += 32) {
            const int64_t ic = k / (p.kh * p.kw);
            const int64_t kernel_pos = k - ic * (p.kh * p.kw);
            const int64_t ky = kernel_pos / p.kw;
            const int64_t kx = kernel_pos - ky * p.kw;

            const int64_t iy = oy * p.stride_h - p.pad_h + ky * p.dilation_h;
            const int64_t ix = ox * p.stride_w - p.pad_w + kx * p.dilation_w;

            if (iy >= 0 && iy < p.hin && ix >= 0 && ix < p.win) {
                const int64_t input_offset =
                    n * p.xs[0]
                    + (group * p.cin_per_group + ic) * p.xs[1]
                    + iy * p.xs[2]
                    + ix * p.xs[3];

                const int64_t weight_offset =
                    oc * p.ws[0] + ic * p.ws[1] + ky * p.ws[2] + kx * p.ws[3];

                acc = fmaf(x[input_offset], weight[weight_offset], acc);
            }
        }

        // Sum the reduction dimension across lanes in this warp.
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, offset);
        }

        if (lane == 0) {
            channel_min = fminf(channel_min, acc + bias[oc * p.bias_stride]);
        }
    }

    __shared__ float warp_mins[WARPS];
    if (lane == 0) {
        warp_mins[warp] = channel_min;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < WARPS) ? warp_mins[lane] : INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
        }

        if (lane == 0) {
            v = tanhf(v);
            v = tanhf(v);
            out[n * (p.out_h * p.out_w) + pixel] = v;
        }
    }
}

template <int WARPS>
static void launch_conv_min_tanh(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    const ConvParams& p,
    cudaStream_t stream)
{
    const dim3 blocks(
        static_cast<unsigned int>(p.out_h * p.out_w),
        static_cast<unsigned int>(p.n));
    conv_min_tanh_kernel<WARPS><<<blocks, WARPS * 32, 0, stream>>>(
        x, weight, bias, out, p);
}

torch::Tensor conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(),
                "Inputs must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "Expected float32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "Expected NCHW input, OIHW weight, and 1D bias");

    c10::cuda::CUDAGuard device_guard(x.device());

    ConvParams p{};
    p.n = x.size(0);
    p.cin = x.size(1);
    p.hin = x.size(2);
    p.win = x.size(3);
    p.cout = weight.size(0);
    p.cin_per_group = weight.size(1);
    p.kh = weight.size(2);
    p.kw = weight.size(3);
    p.stride_h = stride_h;
    p.stride_w = stride_w;
    p.pad_h = pad_h;
    p.pad_w = pad_w;
    p.dilation_h = dilation_h;
    p.dilation_w = dilation_w;

    TORCH_CHECK(groups > 0 && p.cin == p.cin_per_group * groups,
                "Input channels are incompatible with groups");
    TORCH_CHECK(p.cout % groups == 0, "Output channels must be divisible by groups");
    TORCH_CHECK(bias.numel() == p.cout, "Bias size must match output channels");

    p.out_per_group = p.cout / groups;
    p.out_h = (p.hin + 2 * pad_h - dilation_h * (p.kh - 1) - 1) / stride_h + 1;
    p.out_w = (p.win + 2 * pad_w - dilation_w * (p.kw - 1) - 1) / stride_w + 1;
    TORCH_CHECK(p.out_h > 0 && p.out_w > 0, "Invalid convolution output size");

    for (int i = 0; i < 4; ++i) {
        p.xs[i] = x.stride(i);
        p.ws[i] = weight.stride(i);
    }
    p.bias_stride = bias.stride(0);

    auto out = torch::empty({p.n, 1, p.out_h, p.out_w}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (p.cout <= 1) {
        launch_conv_min_tanh<1>(
            x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), p, stream);
    } else if (p.cout <= 2) {
        launch_conv_min_tanh<2>(
            x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), p, stream);
    } else if (p.cout <= 4) {
        launch_conv_min_tanh<4>(
            x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), p, stream);
    } else {
        launch_conv_min_tanh<8>(
            x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), p, stream);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cuda_ops = load_inline(
    name="implicit_conv_min_tanh_extension",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _cuda_ops.conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
