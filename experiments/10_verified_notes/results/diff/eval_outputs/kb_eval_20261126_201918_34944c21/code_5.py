import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv2d_tf32(torch::Tensor x, torch::Tensor weight);
torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv2d_tf32", &conv2d_tf32);
    m.def("fused_min_tanh", &fused_min_tanh);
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

__global__ void conv2d_tf32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int batch,
    int in_channels,
    int out_channels,
    int in_h,
    int in_w,
    int kernel_h,
    int kernel_w,
    int out_w,
    int k_total,
    int positions)
{
    constexpr int M_TILE = 32;
    constexpr int N_TILE = 64;
    constexpr int K_TILE = 32;

    __shared__ float a_shared[K_TILE * M_TILE];
    __shared__ float b_shared[N_TILE * K_TILE];
    __shared__ float c_shared[M_TILE * N_TILE];

    const int batch_idx = static_cast<int>(blockIdx.z);
    const int m_base = static_cast<int>(blockIdx.x) * M_TILE;
    const int n_base = static_cast<int>(blockIdx.y) * N_TILE;
    const int tid = static_cast<int>(threadIdx.x);

    const int warp_id = tid >> 5;
    const int m_subtile = warp_id >> 2;
    const int n_subtile = warp_id & 3;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> accum;
    wmma::fill_fragment(accum, 0.0f);

    for (int k_base = 0; k_base < k_total; k_base += K_TILE) {
        // A is stored as column-major [M, K] in shared memory.
        for (int idx = tid; idx < K_TILE * M_TILE; idx += blockDim.x) {
            const int kk = idx / M_TILE;
            const int mm = idx - kk * M_TILE;
            const int global_k = k_base + kk;
            const int global_m = m_base + mm;

            float value = 0.0f;
            if (global_k < k_total && global_m < positions) {
                const int kernel_area = kernel_h * kernel_w;
                const int ic = global_k / kernel_area;
                const int kernel_pos = global_k - ic * kernel_area;
                const int kh = kernel_pos / kernel_w;
                const int kw = kernel_pos - kh * kernel_w;

                const int oh = global_m / out_w;
                const int ow = global_m - oh * out_w;
                const size_t x_offset =
                    ((static_cast<size_t>(batch_idx) * in_channels + ic) *
                         in_h +
                     (oh + kh)) *
                        in_w +
                    (ow + kw);
                value = x[x_offset];
            }
            a_shared[kk * M_TILE + mm] = value;
        }

        // B is stored as column-major [K, N] in shared memory.
        for (int idx = tid; idx < N_TILE * K_TILE; idx += blockDim.x) {
            const int nn = idx / K_TILE;
            const int kk = idx - nn * K_TILE;
            const int global_k = k_base + kk;
            const int global_n = n_base + nn;

            float value = 0.0f;
            if (global_k < k_total && global_n < out_channels) {
                value = weight[
                    static_cast<size_t>(global_n) * k_total + global_k];
            }
            b_shared[nn * K_TILE + kk] = value;
        }

        __syncthreads();

        #pragma unroll
        for (int k_subtile = 0; k_subtile < K_TILE; k_subtile += 8) {
            wmma::fragment<
                wmma::matrix_a, 16, 16, 8,
                wmma::precision::tf32, wmma::col_major> a_frag;
            wmma::fragment<
                wmma::matrix_b, 16, 16, 8,
                wmma::precision::tf32, wmma::col_major> b_frag;

            const float* a_ptr =
                a_shared + k_subtile * M_TILE + m_subtile * 16;
            const float* b_ptr =
                b_shared + n_subtile * 16 * K_TILE + k_subtile;

            wmma::load_matrix_sync(a_frag, a_ptr, M_TILE);
            wmma::load_matrix_sync(b_frag, b_ptr, K_TILE);
            wmma::mma_sync(accum, a_frag, b_frag, accum);
        }

        __syncthreads();
    }

    float* c_ptr =
        c_shared + m_subtile * 16 * N_TILE + n_subtile * 16;
    wmma::store_matrix_sync(c_ptr, accum, N_TILE, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < M_TILE * N_TILE; idx += blockDim.x) {
        const int mm = idx % M_TILE;
        const int nn = idx / M_TILE;
        const int global_m = m_base + mm;
        const int global_n = n_base + nn;

        if (global_m < positions && global_n < out_channels) {
            const size_t out_offset =
                (static_cast<size_t>(batch_idx) * out_channels + global_n) *
                    positions +
                global_m;
            out[out_offset] = c_shared[mm * N_TILE + nn];
        }
    }
}


__global__ void min_tanh_kernel(
    const float* __restrict__ x,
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

    float v = x[batch_offset + s] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float t = x[batch_offset + c * plane + s] + bias[c];
        v = fminf(v, t);
    }

    out[p] = tanhf(tanhf(v));
}


torch::Tensor conv2d_tf32(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(
        x.is_contiguous() && weight.is_contiguous(),
        "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4, "expected NCHW tensors");
    TORCH_CHECK(x.device() == weight.device(), "inputs must share a device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(
        static_cast<int>(weight.size(1)) == in_channels,
        "weight/input channel mismatch");

    const int out_h = in_h - kernel_h + 1;
    const int out_w = in_w - kernel_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "kernel is larger than input");

    const int positions = out_h * out_w;
    const int k_total = in_channels * kernel_h * kernel_w;

    auto out = torch::empty(
        {batch, out_channels, out_h, out_w}, x.options());

    const dim3 grid(
        (positions + 31) / 32,
        (out_channels + 63) / 64,
        batch);
    constexpr int threads = 256;

    conv2d_tf32_kernel<<<
        grid, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        out.data_ptr<float>(),
        batch,
        in_channels,
        out_channels,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        out_w,
        k_total,
        positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(
        x.is_contiguous() && bias.is_contiguous(),
        "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int plane = h * w;
    const int total = n * plane;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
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
            name="modelnew_tf32_implicit_conv",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-arch=sm_80"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._postprocess = _get_extension()

    def forward(self, x):
        if (
            self.conv.groups != 1
            or self.conv.stride != (1, 1)
            or self.conv.padding != (0, 0)
            or self.conv.dilation != (1, 1)
        ):
            raise RuntimeError(
                "This implementation supports the default Conv2d settings"
            )

        y = self._postprocess.conv2d_tf32(
            x.contiguous(), self.conv.weight.contiguous()
        )
        return self._postprocess.fused_min_tanh(y, self.conv.bias)
