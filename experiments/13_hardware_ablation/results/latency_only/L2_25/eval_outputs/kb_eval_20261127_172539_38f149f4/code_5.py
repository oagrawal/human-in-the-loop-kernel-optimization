import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv = load_inline(
    name="fused_conv_min_tanh_inline",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output);

torch::Tensor fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "input, weight, and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "this kernel supports float32 tensors");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4,
                "input and weight must be 4D tensors");

    const int64_t n = input.size(0);
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);
    const int64_t oh = h - kh + 1;
    const int64_t ow = w - kw + 1;

    TORCH_CHECK(oh > 0 && ow > 0, "kernel must fit within input");
    TORCH_CHECK(weight.size(1) == input.size(1),
                "input and weight channel counts must match");

    auto output = torch::empty({n, 1, oh, ow}, input.options());
    launch_fused_conv_min_tanh(input, weight, bias, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

constexpr int kThreads = 128;

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t n,
    int64_t cin,
    int64_t h,
    int64_t w,
    int64_t cout,
    int64_t kh,
    int64_t kw,
    int64_t oh,
    int64_t ow,
    int64_t input_s0,
    int64_t input_s1,
    int64_t input_s2,
    int64_t input_s3,
    int64_t weight_s0,
    int64_t weight_s1,
    int64_t weight_s2,
    int64_t weight_s3,
    int64_t bias_s0) {
    const int64_t pixel_index = static_cast<int64_t>(blockIdx.x);
    const int64_t total_pixels = n * oh * ow;
    if (pixel_index >= total_pixels) return;

    const int64_t x = pixel_index % ow;
    const int64_t y = (pixel_index / ow) % oh;
    const int64_t batch = pixel_index / (ow * oh);

    const int tid = threadIdx.x;
    float thread_min = CUDART_INF_F;
    int thread_nan = 0;

    // Threads in a block compute different output channels for one pixel.
    for (int64_t oc = tid; oc < cout; oc += blockDim.x) {
        float acc = bias[oc * bias_s0];

        for (int64_t ic = 0; ic < cin; ++ic) {
            for (int64_t ky = 0; ky < kh; ++ky) {
                for (int64_t kx = 0; kx < kw; ++kx) {
                    const float in_value =
                        input[batch * input_s0 +
                              ic * input_s1 +
                              (y + ky) * input_s2 +
                              (x + kx) * input_s3];
                    const float weight_value =
                        weight[oc * weight_s0 +
                               ic * weight_s1 +
                               ky * weight_s2 +
                               kx * weight_s3];
                    acc = fmaf(in_value, weight_value, acc);
                }
            }
        }

        if (isnan(acc)) {
            thread_nan = 1;
        } else {
            thread_min = fminf(thread_min, acc);
        }
    }

    // Reduce each warp first, then combine the four warp results.
    constexpr unsigned int kFullWarpMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        thread_min = fminf(
            thread_min, __shfl_down_sync(kFullWarpMask, thread_min, offset));
        thread_nan |= __shfl_down_sync(kFullWarpMask, thread_nan, offset);
    }

    __shared__ float warp_min[4];
    __shared__ int warp_nan[4];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        warp_min[warp] = thread_min;
        warp_nan[warp] = thread_nan;
    }
    __syncthreads();

    if (warp == 0) {
        thread_min = lane < 4 ? warp_min[lane] : CUDART_INF_F;
        thread_nan = lane < 4 ? warp_nan[lane] : 0;

        for (int offset = 16; offset > 0; offset >>= 1) {
            thread_min = fminf(
                thread_min, __shfl_down_sync(kFullWarpMask, thread_min, offset));
            thread_nan |= __shfl_down_sync(kFullWarpMask, thread_nan, offset);
        }

        if (lane == 0) {
            const float minimum = thread_nan ? nanf("") : thread_min;
            output[pixel_index] = tanhf(tanhf(minimum));
        }
    }
}

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t cin = input.size(1);
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int64_t cout = weight.size(0);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);
    const int64_t oh = output.size(2);
    const int64_t ow = output.size(3);
    const int64_t total_pixels = n * oh * ow;

    if (total_pixels == 0) return;

    fused_conv_min_tanh_kernel<<<
        static_cast<unsigned int>(total_pixels),
        kThreads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n, cin, h, w, cout, kh, kw, oh, ow,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        weight.stride(0), weight.stride(1), weight.stride(2), weight.stride(3),
        bias.stride(0));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_conv_min_tanh"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_conv.fused_conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
