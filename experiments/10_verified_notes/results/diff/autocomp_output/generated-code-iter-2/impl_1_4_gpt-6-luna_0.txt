import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh(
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh", &fused_conv_min_tanh);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void implicit_gemm_tf32x3_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ conv_out,
    int batch,
    int in_channels,
    int in_h,
    int in_w,
    int out_channels,
    int out_h,
    int out_w,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups,
    int tiles_per_group)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n = blockIdx.z;
    const int group_id = blockIdx.y / tiles_per_group;
    const int tile_in_group = blockIdx.y - group_id * tiles_per_group;
    const int oc0 = group_id * (out_channels / groups) + tile_in_group * 16;
    const int p0 = blockIdx.x * 64 + warp * 16;

    const int plane = out_h * out_w;
    const int cin_per_group = in_channels / groups;
    const int cout_per_group = out_channels / groups;
    const int k_total = cin_per_group * kh * kw;

    __shared__ __align__(32) float a_hi[4][16 * 8];
    __shared__ __align__(32) float a_lo[4][16 * 8];
    __shared__ __align__(32) float b_hi[4][8 * 16];
    __shared__ __align__(32) float b_lo[4][8 * 16];
    __shared__ __align__(32) float c_tile[4][16 * 16];

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < k_total; k0 += 8) {
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            const int row = idx / 8;
            const int kk = idx % 8;
            const int oc = oc0 + row;
            const int q = k0 + kk;

            float v = 0.0f;
            if (oc < out_channels && q < k_total) {
                v = weight[oc * k_total + q];
            }

            const float vh = wmma::__float_to_tf32(v);
            a_hi[warp][idx] = vh;
            a_lo[warp][idx] = wmma::__float_to_tf32(v - vh);
        }

        for (int idx = lane; idx < 8 * 16; idx += 32) {
            const int kk = idx / 16;
            const int col = idx % 16;
            const int q = k0 + kk;
            const int p = p0 + col;

            float v = 0.0f;
            if (q < k_total && p < plane) {
                const int out_y = p / out_w;
                const int out_x = p % out_w;
                const int kernel_plane = kh * kw;
                const int ic_local = q / kernel_plane;
                const int kernel_offset = q % kernel_plane;
                const int r = kernel_offset / kw;
                const int s = kernel_offset % kw;

                const int in_y = out_y * stride_h - pad_h + r * dilation_h;
                const int in_x = out_x * stride_w - pad_w + s * dilation_w;

                if (in_y >= 0 && in_y < in_h && in_x >= 0 && in_x < in_w) {
                    const int ic = group_id * cin_per_group + ic_local;
                    v = x[((n * in_channels + ic) * in_h + in_y) * in_w + in_x];
                }
            }

            const float vh = wmma::__float_to_tf32(v);
            b_hi[warp][idx] = vh;
            b_lo[warp][idx] = wmma::__float_to_tf32(v - vh);
        }

        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag_hi;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag_hi;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag_lo;

        wmma::load_matrix_sync(a_frag_hi, a_hi[warp], 8);
        wmma::load_matrix_sync(a_frag_lo, a_lo[warp], 8);
        wmma::load_matrix_sync(b_frag_hi, b_hi[warp], 16);
        wmma::load_matrix_sync(b_frag_lo, b_lo[warp], 16);

        // Three TF32 products retain FP32-like accuracy while using Tensor Cores.
        wmma::mma_sync(acc, a_frag_hi, b_frag_hi, acc);
        wmma::mma_sync(acc, a_frag_lo, b_frag_hi, acc);
        wmma::mma_sync(acc, a_frag_hi, b_frag_lo, acc);

        __syncwarp();
    }

    wmma::store_matrix_sync(c_tile[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();

    for (int idx = lane; idx < 16 * 16; idx += 32) {
        const int oc = oc0 + idx / 16;
        const int p = p0 + idx % 16;
        if (oc < out_channels && p < plane) {
            conv_out[(n * out_channels + oc) * plane + p] = c_tile[warp][idx];
        }
    }
}

__global__ void min_tanh_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int plane,
    int total)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;

    const int n = p / plane;
    const int s = p - n * plane;
    const int batch_offset = n * channels * plane;

    float v = conv_out[batch_offset + s] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float t = conv_out[batch_offset + c * plane + s] + bias[c];
        v = fminf(v, t);
    }
    out[p] = tanhf(tanhf(v));
}

torch::Tensor fused_conv_min_tanh(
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
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight");
    TORCH_CHECK(groups > 0, "groups must be positive");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int cin_per_group = static_cast<int>(weight.size(1));
    const int kh = static_cast<int>(weight.size(2));
    const int kw = static_cast<int>(weight.size(3));

    TORCH_CHECK(in_channels == cin_per_group * groups,
                "input channels do not match weight and groups");
    TORCH_CHECK(out_channels % groups == 0 && bias.numel() == out_channels,
                "invalid output channels or bias size");

    const int out_h = static_cast<int>(
        (in_h + 2 * pad_h - dilation_h * (kh - 1) - 1) / stride_h + 1);
    const int out_w = static_cast<int>(
        (in_w + 2 * pad_w - dilation_w * (kw - 1) - 1) / stride_w + 1);
    TORCH_CHECK(out_h > 0 && out_w > 0, "invalid convolution output size");

    const int plane = out_h * out_w;
    const int total = batch * plane;
    const int cout_per_group = out_channels / groups;
    const int tiles_per_group = (cout_per_group + 15) / 16;

    auto conv_out = torch::empty(
        {batch, out_channels, out_h, out_w}, x.options());
    auto out = torch::empty({batch, 1, out_h, out_w}, x.options());

    const dim3 conv_grid(
        (plane + 63) / 64,
        static_cast<unsigned int>(groups * tiles_per_group),
        batch);

    implicit_gemm_tf32x3_kernel<<<
        conv_grid, 128, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        conv_out.data_ptr<float>(),
        batch,
        in_channels,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        kh,
        kw,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        static_cast<int>(groups),
        tiles_per_group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    min_tanh_kernel<<<blocks, threads, 0,
                      at::cuda::getCurrentCUDAStream().stream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        out_channels,
        plane,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_tf32x3_inline_conv",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-arch=sm_80"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        torch.backends.cudnn.allow_tf32 = True
        self._cuda = _get_extension()

    def forward(self, x):
        stride_h, stride_w = _pair(self.conv.stride)
        pad_h, pad_w = _pair(self.conv.padding)
        dilation_h, dilation_w = _pair(self.conv.dilation)

        return self._cuda.fused_conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
