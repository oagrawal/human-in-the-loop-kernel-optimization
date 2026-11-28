import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post(
    torch::Tensor conv,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t groups);

torch::Tensor implicit_conv(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_top,
    int64_t pad_left,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t out_h,
    int64_t out_w);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

namespace {

constexpr int THREADS = 256;
constexpr int TILE_SIZE = 8192;

__device__ __forceinline__ void welford_add(
    int& count, float& mean, float& m2, float value) {
    ++count;
    const float delta = value - mean;
    mean += delta / static_cast<float>(count);
    const float delta2 = value - mean;
    m2 += delta * delta2;
}

__device__ __forceinline__ void welford_merge(
    int& count_a, float& mean_a, float& m2_a,
    int count_b, float mean_b, float m2_b) {
    if (count_b == 0) return;
    if (count_a == 0) {
        count_a = count_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }

    const int total = count_a + count_b;
    const float delta = mean_b - mean_a;
    m2_a += m2_b + delta * delta *
            (static_cast<float>(count_a) * static_cast<float>(count_b) /
             static_cast<float>(total));
    mean_a += delta * (static_cast<float>(count_b) /
                       static_cast<float>(total));
    count_a = total;
}

__device__ __forceinline__ float transformed_value(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    int n, int g, int group_offset,
    int channels, int channels_per_group, int spatial) {
    const int local_channel = group_offset / spatial;
    const int pixel = group_offset - local_channel * spatial;
    const int channel = g * channels_per_group + local_channel;
    const int offset = (n * channels + channel) * spatial + pixel;

    const float v = (conv[offset] + conv_bias[channel] + bias[channel])
                    * scale[channel];
    return 1.0f / (1.0f + expf(-v));
}

// One warp computes a 16x16 output tile. Input patches are gathered into
// shared memory as each TF32 GEMM K tile is consumed.
__global__ void implicit_conv_tf32_kernel(
    const float* __restrict__ x,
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
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left,
    int dilation_h,
    int dilation_w) {
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 8;

    const int row_tile = static_cast<int>(blockIdx.x);
    const int col_tile = static_cast<int>(blockIdx.y);
    const int total_rows = batch * out_h * out_w;
    const int reduction_size = in_channels * kernel_h * kernel_w;

    __shared__ __align__(32) float a_tile[WMMA_M * WMMA_K];
    __shared__ __align__(32) float b_tile[WMMA_K * WMMA_N];
    __shared__ __align__(32) float c_tile[WMMA_M * WMMA_N];

    wmma::fragment<
        wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
        wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<
        wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
        wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<
        wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    const int output_spatial = out_h * out_w;
    for (int k_base = 0; k_base < reduction_size; k_base += WMMA_K) {
        // Stage the implicit im2col A tile.
        for (int idx = threadIdx.x; idx < WMMA_M * WMMA_K; idx += 32) {
            const int tile_row = idx / WMMA_K;
            const int tile_k = idx % WMMA_K;
            const int row = row_tile * WMMA_M + tile_row;
            const int k = k_base + tile_k;

            float value = 0.0f;
            if (row < total_rows && k < reduction_size) {
                const int n = row / output_spatial;
                const int output_pos = row - n * output_spatial;
                const int oh = output_pos / out_w;
                const int ow = output_pos - oh * out_w;

                const int kernel_area = kernel_h * kernel_w;
                const int in_channel = k / kernel_area;
                const int kernel_pos = k - in_channel * kernel_area;
                const int kh = kernel_pos / kernel_w;
                const int kw = kernel_pos - kh * kernel_w;

                const int ih = oh * stride_h - pad_top + kh * dilation_h;
                const int iw = ow * stride_w - pad_left + kw * dilation_w;
                if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                    const int input_offset =
                        ((n * in_channels + in_channel) * in_h + ih) * in_w + iw;
                    value = x[input_offset];
                }
            }
            a_tile[idx] = __float_to_tf32(value);
        }

        // Stage the corresponding row-major [K, output-channel] weight tile.
        for (int idx = threadIdx.x; idx < WMMA_K * WMMA_N; idx += 32) {
            const int tile_k = idx / WMMA_N;
            const int tile_col = idx % WMMA_N;
            const int k = k_base + tile_k;
            const int output_channel = col_tile * WMMA_N + tile_col;

            float value = 0.0f;
            if (k < reduction_size && output_channel < out_channels) {
                const int kernel_area = kernel_h * kernel_w;
                const int in_channel = k / kernel_area;
                const int kernel_pos = k - in_channel * kernel_area;
                const int kh = kernel_pos / kernel_w;
                const int kw = kernel_pos - kh * kernel_w;
                const int weight_offset =
                    ((output_channel * in_channels + in_channel) *
                     kernel_h + kh) * kernel_w + kw;
                value = weight[weight_offset];
            }
            b_tile[idx] = __float_to_tf32(value);
        }

        __syncthreads();
        wmma::load_matrix_sync(a_frag, a_tile, WMMA_K);
        wmma::load_matrix_sync(b_frag, b_tile, WMMA_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        __syncthreads();
    }

    wmma::store_matrix_sync(c_tile, acc_frag, WMMA_N, wmma::mem_row_major);

    for (int idx = threadIdx.x; idx < WMMA_M * WMMA_N; idx += 32) {
        const int tile_row = idx / WMMA_N;
        const int tile_col = idx % WMMA_N;
        const int row = row_tile * WMMA_M + tile_row;
        const int output_channel = col_tile * WMMA_N + tile_col;

        if (row < total_rows && output_channel < out_channels) {
            const int n = row / output_spatial;
            const int output_pos = row - n * output_spatial;
            const int output_offset =
                (n * out_channels + output_channel) * output_spatial + output_pos;
            output[output_offset] = c_tile[idx];
        }
    }
}

__global__ void transform_and_partial_stats_kernel(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    float* partials,
    int batch,
    int channels,
    int spatial,
    int channels_per_group,
    int groups,
    int group_elements,
    int tiles_per_group) {
    const int block = blockIdx.x;
    const int tile = block % tiles_per_group;
    const int sample_group = block / tiles_per_group;
    const int n = sample_group / groups;
    const int g = sample_group - n * groups;

    const int tile_start = tile * TILE_SIZE;
    const int valid = min(TILE_SIZE, group_elements - tile_start);

    int count = 0;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (int q = threadIdx.x; q < valid; q += blockDim.x) {
        const int group_offset = tile_start + q;
        const float z = transformed_value(
            conv, conv_bias, bias, scale, n, g, group_offset,
            channels, channels_per_group, spatial);
        welford_add(count, mean, m2, z);
    }

    __shared__ int counts[THREADS];
    __shared__ float means[THREADS];
    __shared__ float m2s[THREADS];

    counts[threadIdx.x] = count;
    means[threadIdx.x] = mean;
    m2s[threadIdx.x] = m2;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int ca = counts[threadIdx.x];
            float ma = means[threadIdx.x];
            float va = m2s[threadIdx.x];
            welford_merge(ca, ma, va,
                          counts[threadIdx.x + stride],
                          means[threadIdx.x + stride],
                          m2s[threadIdx.x + stride]);
            counts[threadIdx.x] = ca;
            means[threadIdx.x] = ma;
            m2s[threadIdx.x] = va;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int record = block;
        partials[record * 3 + 0] = means[0];
        partials[record * 3 + 1] = m2s[0];
        partials[record * 3 + 2] = static_cast<float>(counts[0]);
    }
}

__global__ void normalize_and_write_kernel(
    const float* conv,
    const float* conv_bias,
    const float* bias,
    const float* scale,
    const float* gamma,
    const float* beta,
    const float* partials,
    float* output,
    int batch,
    int channels,
    int spatial,
    int channels_per_group,
    int groups,
    int group_elements,
    int tiles_per_group) {
    const int block = blockIdx.x;
    const int tile = block % tiles_per_group;
    const int sample_group = block / tiles_per_group;
    const int n = sample_group / groups;
    const int g = sample_group - n * groups;

    __shared__ int counts[THREADS];
    __shared__ float means[THREADS];
    __shared__ float m2s[THREADS];

    int count = 0;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (int p = threadIdx.x; p < tiles_per_group; p += blockDim.x) {
        const int record = sample_group * tiles_per_group + p;
        const int partial_count =
            static_cast<int>(partials[record * 3 + 2]);
        welford_merge(count, mean, m2,
                      partial_count,
                      partials[record * 3 + 0],
                      partials[record * 3 + 1]);
    }

    counts[threadIdx.x] = count;
    means[threadIdx.x] = mean;
    m2s[threadIdx.x] = m2;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int ca = counts[threadIdx.x];
            float ma = means[threadIdx.x];
            float va = m2s[threadIdx.x];
            welford_merge(ca, ma, va,
                          counts[threadIdx.x + stride],
                          means[threadIdx.x + stride],
                          m2s[threadIdx.x + stride]);
            counts[threadIdx.x] = ca;
            means[threadIdx.x] = ma;
            m2s[threadIdx.x] = va;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float variance = m2s[0] / static_cast<float>(counts[0]);
        m2s[0] = rsqrtf(fmaxf(variance, 0.0f) + 1.0e-5f);
    }
    __syncthreads();

    const int tile_start = tile * TILE_SIZE;
    const int valid = min(TILE_SIZE, group_elements - tile_start);
    for (int q = threadIdx.x; q < valid; q += blockDim.x) {
        const int group_offset = tile_start + q;
        const int local_channel = group_offset / spatial;
        const int channel = g * channels_per_group + local_channel;
        const int output_offset =
            (n * channels + channel) * spatial + group_offset % spatial;

        const float z = transformed_value(
            conv, conv_bias, bias, scale, n, g, group_offset,
            channels, channels_per_group, spatial);
        output[output_offset] =
            (z - means[0]) * m2s[0] * gamma[channel] + beta[channel];
    }
}

}  // namespace

torch::Tensor implicit_conv(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_top,
    int64_t pad_left,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t out_h,
    int64_t out_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be FP32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be FP32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4, "expected NCHW input and OIHW weight");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int output_h = static_cast<int>(out_h);
    const int output_w = static_cast<int>(out_w);
    const int total_rows = batch * output_h * output_w;

    auto output = torch::empty(
        {batch, out_channels, output_h, output_w}, x.options());
    const dim3 grid((total_rows + 15) / 16, (out_channels + 15) / 16);
    const dim3 block(32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    implicit_conv_tf32_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        in_channels,
        in_h,
        in_w,
        out_channels,
        output_h,
        output_w,
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_top),
        static_cast<int>(pad_left),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor fused_post(
    torch::Tensor conv,
    torch::Tensor conv_bias,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t groups) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be FP32");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous");

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    const int group_count = static_cast<int>(groups);
    TORCH_CHECK(group_count > 0 && channels % group_count == 0,
                "channels must be divisible by groups");

    const int channels_per_group = channels / group_count;
    const int group_elements = channels_per_group * spatial;
    const int tiles_per_group =
        (group_elements + TILE_SIZE - 1) / TILE_SIZE;
    const int total_blocks = batch * group_count * tiles_per_group;

    auto output = torch::empty_like(conv);
    auto partials = torch::empty({total_blocks * 3}, conv.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    transform_and_partial_stats_kernel<<<total_blocks, THREADS, 0, stream>>>(
        conv.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        partials.data_ptr<float>(),
        batch,
        channels,
        spatial,
        channels_per_group,
        group_count,
        group_elements,
        tiles_per_group);

    normalize_and_write_kernel<<<total_blocks, THREADS, 0, stream>>>(
        conv.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        partials.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        channels,
        spatial,
        channels_per_group,
        group_count,
        group_elements,
        tiles_per_group);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_extension = load_inline(
    name="implicit_tf32_conv_fused_post_groupnorm",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["implicit_conv", "fused_post"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by fused bias, scale, sigmoid, and group normalization.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        num_groups,
        bias_shape,
        scale_shape,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.num_groups = num_groups

    @staticmethod
    def _pair(value):
        if isinstance(value, tuple):
            return value
        return (value, value)

    def forward(self, x):
        stride_h, stride_w = self._pair(self.conv.stride)
        dilation_h, dilation_w = self._pair(self.conv.dilation)
        kernel_h, kernel_w = self.conv.weight.shape[2:]
        in_h, in_w = x.shape[2:]

        if isinstance(self.conv.padding, str):
            if self.conv.padding == "valid":
                pad_top = pad_left = 0
                out_h = (in_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
                out_w = (in_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
            else:  # "same"
                out_h = (in_h + stride_h - 1) // stride_h
                out_w = (in_w + stride_w - 1) // stride_w
                total_pad_h = max(
                    (out_h - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 - in_h,
                    0,
                )
                total_pad_w = max(
                    (out_w - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 - in_w,
                    0,
                )
                pad_top = total_pad_h // 2
                pad_left = total_pad_w // 2
        else:
            pad_top, pad_left = self._pair(self.conv.padding)
            out_h = (
                in_h + 2 * pad_top - dilation_h * (kernel_h - 1) - 1
            ) // stride_h + 1
            out_w = (
                in_w + 2 * pad_left - dilation_w * (kernel_w - 1) - 1
            ) // stride_w + 1

        conv_output = _fused_extension.implicit_conv(
            x,
            self.conv.weight,
            stride_h,
            stride_w,
            pad_top,
            pad_left,
            dilation_h,
            dilation_w,
            out_h,
            out_w,
        )
        return _fused_extension.fused_post(
            conv_output,
            self.conv.bias,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.num_groups,
        )
