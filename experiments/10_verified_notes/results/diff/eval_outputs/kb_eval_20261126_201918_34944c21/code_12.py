import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cuda_cpp = r"""
#include <torch/extension.h>

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

__global__ void implicit_gemm_conv_tf32x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int in_height,
    int in_width,
    int out_height,
    int out_width,
    int kernel_height,
    int kernel_width,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int64_t xs0,
    int64_t xs1,
    int64_t xs2,
    int64_t xs3,
    int64_t ws0,
    int64_t ws1,
    int64_t ws2,
    int64_t ws3) {
    // Four independent 16x16 WMMA tiles per CTA, one per warp.
    __shared__ __align__(32) float a_hi[4][16 * 32];
    __shared__ __align__(32) float a_lo[4][16 * 32];
    __shared__ __align__(32) float b_hi[4][32 * 16];
    __shared__ __align__(32) float b_lo[4][32 * 16];
    __shared__ __align__(32) float result[4][16 * 16];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.z;
    const int row_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;
    const int channel_base = static_cast<int>(blockIdx.y) * 16;
    const int spatial = out_height * out_width;
    const int reduction = in_channels * kernel_height * kernel_width;

    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major> af;
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major> alf;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major> bf;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major> blf;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf;
    wmma::fill_fragment(cf, 0.0f);

    for (int k_base = 0; k_base < reduction; k_base += 32) {
        // Build one 16x32 input-patch tile and one 32x16 weight tile.
        for (int idx = lane; idx < 16 * 32; idx += 32) {
            const int r = idx / 32;
            const int kk = idx % 32;
            const int p = row_base + r;
            const int k = k_base + kk;
            float v = 0.0f;

            if (p < spatial && k < reduction) {
                const int oh = p / out_width;
                const int ow = p - oh * out_width;
                const int ic = k / (kernel_height * kernel_width);
                const int rem = k - ic * kernel_height * kernel_width;
                const int kh = rem / kernel_width;
                const int kw = rem - kh * kernel_width;
                const int iy = oh * stride_h - pad_h + kh * dilation_h;
                const int ix = ow * stride_w - pad_w + kw * dilation_w;

                if (iy >= 0 && iy < in_height && ix >= 0 && ix < in_width) {
                    const int64_t offset =
                        static_cast<int64_t>(n) * xs0 +
                        static_cast<int64_t>(ic) * xs1 +
                        static_cast<int64_t>(iy) * xs2 +
                        static_cast<int64_t>(ix) * xs3;
                    v = input[offset];
                }
            }

            const float hi = __float_to_tf32(v);
            a_hi[warp][idx] = hi;
            a_lo[warp][idx] = v - hi;
        }

        for (int idx = lane; idx < 32 * 16; idx += 32) {
            const int kk = idx / 16;
            const int col = idx % 16;
            const int k = k_base + kk;
            const int oc = channel_base + col;
            float v = 0.0f;

            if (k < reduction && oc < out_channels) {
                const int ic = k / (kernel_height * kernel_width);
                const int rem = k - ic * kernel_height * kernel_width;
                const int kh = rem / kernel_width;
                const int kw = rem - kh * kernel_width;
                const int64_t offset =
                    static_cast<int64_t>(oc) * ws0 +
                    static_cast<int64_t>(ic) * ws1 +
                    static_cast<int64_t>(kh) * ws2 +
                    static_cast<int64_t>(kw) * ws3;
                v = weight[offset];
            }

            const float hi = __float_to_tf32(v);
            b_hi[warp][idx] = hi;
            b_lo[warp][idx] = v - hi;
        }

        __syncthreads();

        // Accumulate high*high, high*low, and low*high tensor-core products.
        #pragma unroll
        for (int sub = 0; sub < 32; sub += 8) {
            wmma::load_matrix_sync(af,  a_hi[warp] + sub,      32);
            wmma::load_matrix_sync(alf, a_lo[warp] + sub,      32);
            wmma::load_matrix_sync(bf,  b_hi[warp] + sub * 16, 16);
            wmma::load_matrix_sync(blf, b_lo[warp] + sub * 16, 16);

            wmma::mma_sync(cf, af,  bf,  cf);
            wmma::mma_sync(cf, af,  blf, cf);
            wmma::mma_sync(cf, alf, bf,  cf);
        }

        wmma::store_matrix_sync(result[warp], cf, 16, wmma::mem_row_major);
        __syncthreads();

        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int r = idx / 16;
            const int c = idx % 16;
            const int p = row_base + r;
            const int oc = channel_base + c;

            if (p < spatial && oc < out_channels) {
                const int oh = p / out_width;
                const int ow = p - oh * out_width;
                const int64_t out_offset =
                    (static_cast<int64_t>(n) * out_channels + oc) * spatial +
                    static_cast<int64_t>(oh) * out_width + ow;
                output[out_offset] = result[warp][idx];
            }
        }

        // Ensure all warps have finished reading shared tiles before reuse.
        __syncthreads();
    }
}

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int spatial) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (p >= spatial) {
        return;
    }

    const int64_t base = (static_cast<int64_t>(n) * channels) * spatial + p;
    float minimum = conv[base] + bias[0];

    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value = conv[base + static_cast<int64_t>(c) * spatial] + bias[c];
        if (value < minimum) {
            minimum = value;
        }
    }

    out[static_cast<int64_t>(n) * spatial + p] = tanhf(tanhf(minimum));
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4, "expected 4D input and weight");
    TORCH_CHECK(input.device() == weight.device(), "input and weight must share a device");
    TORCH_CHECK(weight.size(1) == input.size(1), "groups=1 convolution expected");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch_size = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t in_height = input.size(2);
    const int64_t in_width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_height = weight.size(2);
    const int64_t kernel_width = weight.size(3);

    const int64_t out_height =
        (in_height + 2 * pad_h - dilation_h * (kernel_height - 1) - 1) / stride_h + 1;
    const int64_t out_width =
        (in_width + 2 * pad_w - dilation_w * (kernel_width - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_height > 0 && out_width > 0, "invalid convolution output size");

    auto output = torch::empty(
        {batch_size, out_channels, out_height, out_width}, input.options());

    const int spatial = static_cast<int>(out_height * out_width);
    const dim3 grid((spatial + 63) / 64,
                    (static_cast<int>(out_channels) + 15) / 16,
                    static_cast<unsigned int>(batch_size));

    implicit_gemm_conv_tf32x3_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(in_channels),
        static_cast<int>(out_channels),
        static_cast<int>(in_height),
        static_cast<int>(in_width),
        static_cast<int>(out_height),
        static_cast<int>(out_width),
        static_cast<int>(kernel_height),
        static_cast<int>(kernel_width),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        weight.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv.device());

    const int n = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    auto out = torch::empty({n, 1, height, width}, conv.options());
    constexpr int threads = 256;
    const dim3 blocks((spatial + threads - 1) / threads, n);

    reduce_bias_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_conv_module = load_inline(
    name="implicit_gemm_conv_tf32x3",
    cpp_sources=_cuda_cpp,
    cuda_sources=_cuda_src,
    functions=["conv2d_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by a channel-wise minimum and two tanh operations.
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = _conv_module.conv2d_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _conv_module.postprocess_cuda(conv_out, self.conv.bias)
