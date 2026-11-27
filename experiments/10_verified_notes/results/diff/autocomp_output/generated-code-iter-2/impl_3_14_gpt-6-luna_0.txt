import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cuda_cpp = r"""
#include <torch/extension.h>

torch::Tensor conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias);
"""


_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void implicit_gemm_tf32_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int batches,
    int in_channels,
    int height,
    int width,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups) {
    constexpr int M = 16;
    constexpr int N = 8;
    constexpr int K_TILE = 8;

    const int spatial = out_h * out_w;
    const int in_channels_per_group = in_channels / groups;
    const int out_channels_per_group = out_channels / groups;
    const int output_channel_tiles = (out_channels_per_group + N - 1) / N;

    const int batch = blockIdx.z;
    const int group = blockIdx.y / output_channel_tiles;
    const int output_channel_tile = blockIdx.y % output_channel_tiles;
    const int first_output_channel =
        group * out_channels_per_group + output_channel_tile * N;
    const int first_position = blockIdx.x * M;

    const int kernel_area = kernel_h * kernel_w;
    const int reduction_size = in_channels_per_group * kernel_area;

    __shared__ __align__(32) float a_hi[M * K_TILE];
    __shared__ __align__(32) float a_lo[M * K_TILE];
    __shared__ __align__(32) float b_hi[K_TILE * N];
    __shared__ __align__(32) float b_lo[K_TILE * N];
    __shared__ __align__(32) float result[M * N];

    wmma::fragment<wmma::accumulator, M, N, K_TILE, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);

    for (int k_base = 0; k_base < reduction_size; k_base += K_TILE) {
        // Construct the implicit input-patch matrix and the weight matrix.
        for (int index = threadIdx.x; index < M * K_TILE; index += blockDim.x) {
            const int row = index / K_TILE;
            const int k_local = index % K_TILE;
            const int position = first_position + row;
            const int k = k_base + k_local;

            float value = 0.0f;
            if (position < spatial && k < reduction_size) {
                const int channel_in_group = k / kernel_area;
                const int kernel_index = k % kernel_area;
                const int kernel_y = kernel_index / kernel_w;
                const int kernel_x = kernel_index % kernel_w;
                const int output_y = position / out_w;
                const int output_x = position % out_w;
                const int input_y =
                    output_y * stride_h - pad_h + kernel_y * dilation_h;
                const int input_x =
                    output_x * stride_w - pad_w + kernel_x * dilation_w;

                if (input_y >= 0 && input_y < height &&
                    input_x >= 0 && input_x < width) {
                    const int input_channel =
                        group * in_channels_per_group + channel_in_group;
                    const int64_t input_index =
                        ((static_cast<int64_t>(batch) * in_channels +
                          input_channel) *
                             height +
                         input_y) *
                            width +
                        input_x;
                    value = x[input_index];
                }
            }

            const float high = __float_to_tf32(value);
            a_hi[index] = high;
            a_lo[index] = __float_to_tf32(value - high);
        }

        for (int index = threadIdx.x; index < K_TILE * N; index += blockDim.x) {
            const int k_local = index / N;
            const int output_channel_local = index % N;
            const int k = k_base + k_local;
            const int output_channel =
                first_output_channel + output_channel_local;

            float value = 0.0f;
            if (k < reduction_size &&
                output_channel < (group + 1) * out_channels_per_group) {
                const int64_t weight_index =
                    static_cast<int64_t>(output_channel) * reduction_size + k;
                value = weight[weight_index];
            }

            const float high = __float_to_tf32(value);
            b_hi[index] = high;
            b_lo[index] = __float_to_tf32(value - high);
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> a_high;
        wmma::fragment<wmma::matrix_a, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> a_low;
        wmma::fragment<wmma::matrix_b, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> b_high;
        wmma::fragment<wmma::matrix_b, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> b_low;

        wmma::load_matrix_sync(a_high, a_hi, K_TILE);
        wmma::load_matrix_sync(a_low, a_lo, K_TILE);
        wmma::load_matrix_sync(b_high, b_hi, N);
        wmma::load_matrix_sync(b_low, b_lo, N);

        // High-high plus the two cross terms approximates FP32 multiplication.
        wmma::mma_sync(accumulator, a_high, b_high, accumulator);
        wmma::mma_sync(accumulator, a_high, b_low, accumulator);
        wmma::mma_sync(accumulator, a_low, b_high, accumulator);

        __syncthreads();
    }

    wmma::store_matrix_sync(result, accumulator, N, wmma::mem_row_major);
    __syncthreads();

    for (int index = threadIdx.x; index < M * N; index += blockDim.x) {
        const int row = index / N;
        const int output_channel_local = index % N;
        const int position = first_position + row;
        const int output_channel = first_output_channel + output_channel_local;

        if (position < spatial &&
            output_channel < (group + 1) * out_channels_per_group) {
            const int64_t output_index =
                (static_cast<int64_t>(batch) * out_channels + output_channel) *
                    spatial +
                position;
            out[output_index] = result[index];
        }
    }
}

torch::Tensor conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                    weight.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight tensors");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batches = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(groups > 0 && in_channels % groups == 0 &&
                    out_channels % groups == 0,
                "invalid convolution groups");
    TORCH_CHECK(weight.size(1) == in_channels / groups,
                "weight input-channel dimension does not match groups");

    const int out_h =
        (height + 2 * static_cast<int>(pad_h) -
         static_cast<int>(dilation_h) * (kernel_h - 1) - 1) /
            static_cast<int>(stride_h) +
        1;
    const int out_w =
        (width + 2 * static_cast<int>(pad_w) -
         static_cast<int>(dilation_w) * (kernel_w - 1) - 1) /
            static_cast<int>(stride_w) +
        1;

    auto out = torch::empty(
        {batches, out_channels, out_h, out_w}, x.options());

    constexpr int threads = 32;
    const int spatial = out_h * out_w;
    const int output_channel_tiles =
        (out_channels / static_cast<int>(groups) + 7) / 8;
    const dim3 blocks(
        (spatial + 15) / 16,
        static_cast<unsigned int>(groups) * output_channel_tiles,
        batches);

    implicit_gemm_tf32_conv_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        out.data_ptr<float>(),
        batches,
        in_channels,
        height,
        width,
        out_channels,
        kernel_h,
        kernel_w,
        out_h,
        out_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        static_cast<int>(groups));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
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


_cuda_module = load_inline(
    name="implicit_gemm_tf32_conv_min_tanh",
    cpp_sources=_cuda_cpp,
    cuda_sources=_cuda_source,
    functions=["conv_cuda", "postprocess_cuda"],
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
        conv_out = _cuda_module.conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
        return _cuda_module.postprocess_cuda(conv_out, self.conv.bias)
