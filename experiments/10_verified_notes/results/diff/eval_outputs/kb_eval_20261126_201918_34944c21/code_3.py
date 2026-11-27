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
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

namespace wmma = nvcuda::wmma;

__device__ __forceinline__ float read_conv_input(
    const float* __restrict__ input,
    int batch,
    int channel,
    int ih,
    int iw,
    int channels,
    int height,
    int width) {
    if (ih < 0 || ih >= height || iw < 0 || iw >= width) {
        return 0.0f;
    }
    const int64_t idx =
        ((static_cast<int64_t>(batch) * channels + channel) * height + ih) *
            width +
        iw;
    return input[idx];
}

__global__ void implicit_conv_tf32x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int total_tiles,
    int position_tiles,
    int output_channel_tiles) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int TILE_K = 8;
    constexpr int PLANE = TILE_M * TILE_K;
    constexpr int WARP_SMEM = 4 * PLANE + TILE_M * TILE_N;

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp_in_block;
    if (tile >= total_tiles) {
        return;
    }

    const int tiles_per_batch = position_tiles * output_channel_tiles;
    const int batch = tile / tiles_per_batch;
    const int tile_in_batch = tile - batch * tiles_per_batch;
    const int position_tile = tile_in_batch / output_channel_tiles;
    const int output_channel_tile = tile_in_batch % output_channel_tiles;

    const int64_t position_base = static_cast<int64_t>(position_tile) * TILE_M;
    const int64_t output_position_count = static_cast<int64_t>(out_h) * out_w;
    const int kernel_area = kernel_h * kernel_w;
    const int reduction_size = in_channels * kernel_area;

    extern __shared__ float dynamic_smem[];
    float* smem = dynamic_smem + warp_in_block * WARP_SMEM;
    float* a_hi = smem;
    float* a_lo = a_hi + PLANE;
    float* b_hi = a_lo + PLANE;
    float* b_lo = b_hi + PLANE;
    float* c_tile = b_lo + PLANE;

    wmma::fragment<wmma::matrix_a, TILE_M, TILE_N, TILE_K,
                   float, wmma::row_major> a_hi_frag;
    wmma::fragment<wmma::matrix_a, TILE_M, TILE_N, TILE_K,
                   float, wmma::row_major> a_lo_frag;
    wmma::fragment<wmma::matrix_b, TILE_M, TILE_N, TILE_K,
                   float, wmma::row_major> b_hi_frag;
    wmma::fragment<wmma::matrix_b, TILE_M, TILE_N, TILE_K,
                   float, wmma::row_major> b_lo_frag;
    wmma::fragment<wmma::accumulator, TILE_M, TILE_N, TILE_K, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < reduction_size; k_base += TILE_K) {
        // Fill A: output positions by reduction dimension.
        for (int i = lane; i < PLANE; i += 32) {
            const int m = i & (TILE_M - 1);
            const int kk = i / TILE_M;
            const int reduction_idx = k_base + kk;
            float value = 0.0f;

            if (reduction_idx < reduction_size &&
                position_base + m < output_position_count) {
                const int channel = reduction_idx / kernel_area;
                const int kernel_idx = reduction_idx - channel * kernel_area;
                const int kh = kernel_idx / kernel_w;
                const int kw = kernel_idx - kh * kernel_w;
                const int64_t position = position_base + m;
                const int oh = static_cast<int>(position / out_w);
                const int ow = static_cast<int>(position - static_cast<int64_t>(oh) * out_w);
                const int ih = oh * stride_h - padding_h + kh * dilation_h;
                const int iw = ow * stride_w - padding_w + kw * dilation_w;

                value = read_conv_input(
                    input, batch, channel, ih, iw,
                    in_channels, height, width);
            }

            const float hi = __float_to_tf32(value);
            a_hi[m * TILE_K + kk] = hi;
            a_lo[m * TILE_K + kk] = value - hi;
        }

        // Fill B: reduction dimension by output channels.
        for (int i = lane; i < TILE_K * TILE_N; i += 32) {
            const int kk = i & (TILE_K - 1);
            const int n = i / TILE_K;
            const int reduction_idx = k_base + kk;
            float value = 0.0f;

            if (reduction_idx < reduction_size &&
                output_channel_tile * TILE_N + n < out_channels) {
                const int channel = reduction_idx / kernel_area;
                const int kernel_idx = reduction_idx - channel * kernel_area;
                const int kh = kernel_idx / kernel_w;
                const int kw = kernel_idx - kh * kernel_w;
                const int oc = output_channel_tile * TILE_N + n;
                const int64_t weight_idx =
                    ((static_cast<int64_t>(oc) * in_channels + channel) *
                         kernel_h +
                     kh) *
                        kernel_w +
                    kw;
                value = weight[weight_idx];
            }

            const float hi = __float_to_tf32(value);
            b_hi[kk * TILE_N + n] = hi;
            b_lo[kk * TILE_N + n] = value - hi;
        }

        __syncwarp();

        wmma::load_matrix_sync(a_hi_frag, a_hi, TILE_K);
        wmma::load_matrix_sync(a_lo_frag, a_lo, TILE_K);
        wmma::load_matrix_sync(b_hi_frag, b_hi, TILE_N);
        wmma::load_matrix_sync(b_lo_frag, b_lo, TILE_N);

        // Three-term TF32 decomposition: Ah*Bh + Al*Bh + Ah*Bl.
        wmma::mma_sync(
            acc_frag, a_hi_frag, b_hi_frag, acc_frag,
            wmma::experimental::precision::tf32);
        wmma::mma_sync(
            acc_frag, a_lo_frag, b_hi_frag, acc_frag,
            wmma::experimental::precision::tf32);
        wmma::mma_sync(
            acc_frag, a_hi_frag, b_lo_frag, acc_frag,
            wmma::experimental::precision::tf32);

        __syncwarp();
    }

    // Store the tile column-major in shared memory so lanes can write
    // adjacent output positions contiguously in NCHW layout.
    wmma::store_matrix_sync(c_tile, acc_frag, TILE_M, wmma::mem_col_major);
    __syncwarp();

    for (int i = lane; i < TILE_M * TILE_N; i += 32) {
        const int m = i & (TILE_M - 1);
        const int n = i / TILE_M;
        const int64_t position = position_base + m;
        const int oc = output_channel_tile * TILE_N + n;

        if (position < output_position_count && oc < out_channels) {
            const int64_t output_idx =
                (static_cast<int64_t>(batch) * out_channels + oc) *
                    output_position_count +
                position;
            output[output_idx] = c_tile[m + n * TILE_M];
        }
    }
}

torch::Tensor implicit_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                    weight.scalar_type() == at::kFloat,
                "input and weight must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "input and weight must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4,
                "input and weight must be 4D");
    TORCH_CHECK(input.size(1) == weight.size(1),
                "input and weight channel counts must match");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    const int64_t out_h =
        (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) /
            stride_h +
        1;
    const int64_t out_w =
        (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) /
            stride_w +
        1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "invalid convolution output size");

    auto output = torch::empty(
        {batch, out_channels, out_h, out_w}, input.options());

    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int WARPS_PER_BLOCK = 4;

    const int64_t position_tiles = (out_h * out_w + TILE_M - 1) / TILE_M;
    const int64_t output_channel_tiles =
        (out_channels + TILE_N - 1) / TILE_N;
    const int64_t total_tiles =
        batch * position_tiles * output_channel_tiles;
    const int blocks =
        static_cast<int>((total_tiles + WARPS_PER_BLOCK - 1) /
                         WARPS_PER_BLOCK);
    constexpr int warp_smem_floats =
        4 * TILE_M * 8 + TILE_M * TILE_N;
    const size_t shared_bytes =
        WARPS_PER_BLOCK * warp_smem_floats * sizeof(float);

    implicit_conv_tf32x3_kernel<<<
        blocks, WARPS_PER_BLOCK * 32, shared_bytes,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<int>(batch),
        static_cast<int>(in_channels),
        static_cast<int>(out_channels),
        static_cast<int>(height),
        static_cast<int>(width),
        static_cast<int>(kernel_h),
        static_cast<int>(kernel_w),
        static_cast<int>(out_h),
        static_cast<int>(out_w),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(padding_h),
        static_cast<int>(padding_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        static_cast<int>(total_tiles),
        static_cast<int>(position_tiles),
        static_cast<int>(output_channel_tiles));

    return output;
}

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t plane_size,
    int channels) {
    int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= total_positions) {
        return;
    }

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
    reduce_bias_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        plane_size,
        channels);

    return out;
}
"""

_cuda_module = load_inline(
    name="implicit_conv_tf32x3_with_postprocess",
    cpp_sources=_cuda_cpp,
    cuda_sources=_cuda_source,
    functions=["implicit_conv_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by channel-wise minimum and two tanh operations.
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _cuda_module.implicit_conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _cuda_module.postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
