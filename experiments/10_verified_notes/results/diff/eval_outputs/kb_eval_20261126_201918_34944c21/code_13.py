import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cuda_cpp = r"""
#include <torch/extension.h>

torch::Tensor implicit_conv_cuda(
    torch::Tensor input,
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

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void implicit_conv_tf32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int in_h,
    int in_w,
    int out_channels,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int in_channels_per_group,
    int out_channels_per_group,
    int groups,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {

    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int TILE_K = 8;

    const int group = blockIdx.z;
    const int row_start = blockIdx.x * TILE_M;
    const int col_start = blockIdx.y * TILE_N;
    const int output_spatial = out_h * out_w;
    const int total_rows = batch * output_spatial;
    const int reduction_size = in_channels_per_group * kernel_h * kernel_w;

    __shared__ __align__(32) float shared_a[TILE_M * TILE_K];
    __shared__ __align__(32) float shared_b[TILE_K * TILE_N];
    __shared__ __align__(32) float shared_c[TILE_M * TILE_N];

    wmma::fragment<
        wmma::matrix_a, TILE_M, TILE_N, TILE_K,
        wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<
        wmma::matrix_b, TILE_M, TILE_N, TILE_K,
        wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<
        wmma::accumulator, TILE_M, TILE_N, TILE_K, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    const int linear_thread = threadIdx.x;
    const int input_group_offset = group * in_channels_per_group;
    const int output_group_offset = group * out_channels_per_group;

    for (int k_base = 0; k_base < reduction_size; k_base += TILE_K) {
        for (int idx = linear_thread; idx < TILE_M * TILE_K; idx += blockDim.x) {
            const int row_in_tile = idx / TILE_K;
            const int k_in_tile = idx % TILE_K;
            const int row = row_start + row_in_tile;
            const int k = k_base + k_in_tile;

            float value = 0.0f;
            if (row < total_rows && k < reduction_size) {
                const int batch_idx = row / output_spatial;
                const int out_pos = row % output_spatial;
                const int out_y = out_pos / out_w;
                const int out_x = out_pos % out_w;

                const int filter_area = kernel_h * kernel_w;
                const int input_channel = k / filter_area;
                const int filter_pos = k % filter_area;
                const int filter_y = filter_pos / kernel_w;
                const int filter_x = filter_pos % kernel_w;

                const int in_y = out_y * stride_h - pad_h + filter_y * dilation_h;
                const int in_x = out_x * stride_w - pad_w + filter_x * dilation_w;

                if (in_y >= 0 && in_y < in_h && in_x >= 0 && in_x < in_w) {
                    const int input_channel_global = input_group_offset + input_channel;
                    const int64_t input_offset =
                        ((static_cast<int64_t>(batch_idx) * in_channels + input_channel_global)
                         * in_h + in_y) * in_w + in_x;
                    value = input[input_offset];
                }
            }
            shared_a[idx] = __float_to_tf32(value);
        }

        for (int idx = linear_thread; idx < TILE_K * TILE_N; idx += blockDim.x) {
            const int k_in_tile = idx / TILE_N;
            const int col_in_tile = idx % TILE_N;
            const int k = k_base + k_in_tile;
            const int out_channel_local = col_start + col_in_tile;

            float value = 0.0f;
            if (k < reduction_size && out_channel_local < out_channels_per_group) {
                const int filter_area = kernel_h * kernel_w;
                const int input_channel = k / filter_area;
                const int filter_pos = k % filter_area;
                const int filter_y = filter_pos / kernel_w;
                const int filter_x = filter_pos % kernel_w;
                const int out_channel_global = output_group_offset + out_channel_local;

                const int64_t weight_offset =
                    ((static_cast<int64_t>(out_channel_global) * in_channels_per_group
                      + input_channel) * kernel_h + filter_y) * kernel_w + filter_x;
                value = weight[weight_offset];
            }
            shared_b[idx] = __float_to_tf32(value);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, shared_a, TILE_K);
        wmma::load_matrix_sync(b_frag, shared_b, TILE_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(shared_c, acc_frag, TILE_N, wmma::mem_row_major);
    __syncthreads();

    for (int idx = linear_thread; idx < TILE_M * TILE_N; idx += blockDim.x) {
        const int row_in_tile = idx / TILE_N;
        const int col_in_tile = idx % TILE_N;
        const int row = row_start + row_in_tile;
        const int out_channel_local = col_start + col_in_tile;

        if (row < total_rows && out_channel_local < out_channels_per_group) {
            const int batch_idx = row / output_spatial;
            const int out_pos = row % output_spatial;
            const int out_channel = output_group_offset + out_channel_local;
            const int64_t output_offset =
                (static_cast<int64_t>(batch_idx) * out_channels + out_channel)
                * output_spatial + out_pos;
            output[output_offset] = shared_c[idx];
        }
    }
}

torch::Tensor implicit_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "input and weight must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4, "expected 4D input and weight");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int in_h = static_cast<int>(input.size(2));
    const int in_w = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int in_channels_per_group = static_cast<int>(weight.size(1));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int group_count = static_cast<int>(groups);

    TORCH_CHECK(group_count > 0, "groups must be positive");
    TORCH_CHECK(in_channels == in_channels_per_group * group_count,
                "input channels are incompatible with groups");
    TORCH_CHECK(out_channels % group_count == 0,
                "output channels must be divisible by groups");

    const int out_h =
        (in_h + 2 * static_cast<int>(pad_h)
         - static_cast<int>(dilation_h) * (kernel_h - 1) - 1)
        / static_cast<int>(stride_h) + 1;
    const int out_w =
        (in_w + 2 * static_cast<int>(pad_w)
         - static_cast<int>(dilation_w) * (kernel_w - 1) - 1)
        / static_cast<int>(stride_w) + 1;

    TORCH_CHECK(out_h > 0 && out_w > 0, "convolution output dimensions must be positive");

    const int out_channels_per_group = out_channels / group_count;
    const int total_rows = batch * out_h * out_w;
    auto output = torch::empty(
        {batch, out_channels, out_h, out_w}, input.options());

    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    const dim3 blocks(
        (total_rows + TILE_M - 1) / TILE_M,
        (out_channels_per_group + TILE_N - 1) / TILE_N,
        group_count);

    implicit_conv_tf32_kernel<<<blocks, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        in_channels,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        in_channels_per_group,
        out_channels_per_group,
        group_count,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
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
    name="implicit_tf32_conv_min_tanh",
    cpp_sources=_cuda_cpp,
    cuda_sources=_cuda_src,
    functions=["implicit_conv_cuda", "postprocess_cuda"],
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
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        conv_out = _cuda_module.implicit_conv_cuda(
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
        return _cuda_module.postprocess_cuda(conv_out, self.conv.bias)
