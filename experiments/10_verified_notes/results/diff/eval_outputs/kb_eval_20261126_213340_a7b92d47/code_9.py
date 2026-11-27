import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor nchw_to_nhwc_tiled(torch::Tensor x);
torch::Tensor fused_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nchw_to_nhwc_tiled", &nchw_to_nhwc_tiled);
    m.def("fused_min_tanh_nhwc", &fused_min_tanh_nhwc);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

// Each tile loads adjacent spatial values from NCHW input, transposes through
// padded shared memory, and writes adjacent channels to channels-last output.
__global__ void nchw_to_nhwc_tiled_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w)
{
    __shared__ float tile[32][33];

    const int tx = threadIdx.x;  // spatial on load, channel on store
    const int ty = threadIdx.y;  // channel on load, spatial on store

    const int64_t n = blockIdx.z;
    const int64_t spatial_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * 32;
    const int64_t spatial_size = height * width;

    // NCHW reads: neighboring lanes access neighboring spatial positions.
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {
        const int64_t channel = channel_base + r;
        const int64_t spatial = spatial_base + tx;
        if (channel < channels && spatial < spatial_size) {
            const int64_t h = spatial / width;
            const int64_t w = spatial - h * width;
            tile[r][tx] =
                x[n * stride_n + channel * stride_c + h * stride_h + w * stride_w];
        } else {
            tile[r][tx] = 0.0f;
        }
    }

    __syncthreads();

    // Transposed reads from shared memory make neighboring lanes write
    // neighboring channels in the channels-last output.
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {
        const int64_t spatial = spatial_base + r;
        const int64_t channel = channel_base + tx;
        if (spatial < spatial_size && channel < channels) {
            out[(n * spatial_size + spatial) * channels + channel] =
                tile[tx][r];
        }
    }
}

torch::Tensor nchw_to_nhwc_tiled(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.dim() == 4, "input must be 4D");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t c = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);

    auto out = torch::empty(
        {n, c, h, w},
        x.options().memory_format(at::MemoryFormat::ChannelsLast));

    if (n == 0 || c == 0 || h == 0 || w == 0) {
        return out;
    }

    const dim3 threads(32, 8);
    const dim3 blocks(
        static_cast<unsigned int>((h * w + 31) / 32),
        static_cast<unsigned int>((c + 31) / 32),
        static_cast<unsigned int>(n));

    nchw_to_nhwc_tiled_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        c, h, w,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int total)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int p = blockIdx.x * warps_per_block + warp;

    if (p >= total) return;

    float v = __int_as_float(0x7f800000);
    const int base = p * channels;

    if ((channels & 3) == 0) {
        #pragma unroll 4
        for (int c = lane * 4; c + 3 < channels; c += 128) {
            const float4 a = *reinterpret_cast<const float4*>(y + base + c);
            const float4 b = *reinterpret_cast<const float4*>(bias + c);
            const float m0 = fminf(a.x + b.x, a.y + b.y);
            const float m1 = fminf(a.z + b.z, a.w + b.w);
            v = fminf(v, fminf(m0, m1));
        }
    } else {
        #pragma unroll 4
        for (int c = lane; c < channels; c += 32) {
            v = fminf(v, y[base + c] + bias[c]);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }

    if (lane == 0) {
        out[p] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(
        y.dim() == 4 && bias.dim() == 1,
        "expected a 4D convolution output and 1D bias");
    TORCH_CHECK(
        y.is_contiguous(at::MemoryFormat::ChannelsLast),
        "convolution output must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int n = static_cast<int>(y.size(0));
    const int channels = static_cast<int>(y.size(1));
    const int h = static_cast<int>(y.size(2));
    const int w = static_cast<int>(y.size(3));
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int total = n * h * w;
    auto out = torch::empty({n, 1, h, w}, y.options());
    if (total == 0) {
        return out;
    }

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = (total + warps_per_block - 1) / warps_per_block;

    min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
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
            name="modelnew_tiled_input_conversion_min_tanh",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        self._kernels = _get_extension()

    def forward(self, x):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = self._kernels.nchw_to_nhwc_tiled(x)

        y = self.conv._conv_forward(x, self.conv.weight, None)
        return self._kernels.fused_min_tanh_nhwc(y, self.conv.bias)
