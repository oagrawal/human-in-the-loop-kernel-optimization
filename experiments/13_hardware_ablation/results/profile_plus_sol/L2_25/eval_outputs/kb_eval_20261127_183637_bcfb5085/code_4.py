import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor winograd_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr int THREADS = 256;

// Transform a 3x3 filter: U = G g G^T.
__global__ void transform_weights_kernel(
    const float* __restrict__ weight,
    float* __restrict__ U,
    int64_t cin,
    int64_t cout) {
    const int64_t pair =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pairs = cin * cout;
    if (pair >= pairs) return;

    const int64_t ic = pair % cin;
    const int64_t oc = pair / cin;
    const int64_t base = (oc * cin + ic) * 9;

    const float G[4][3] = {
        {1.f, 0.f, 0.f},
        {0.5f, 0.5f, 0.5f},
        {0.5f, -0.5f, 0.5f},
        {0.f, 0.f, 1.f}
    };

    float tmp[12];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                sum += G[a][i] * weight[base + i * 3 + j];
            }
            tmp[a * 3 + j] = sum;
        }
    }

    const int64_t out_base = pair * 16;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                sum += tmp[a * 3 + j] * G[b][j];
            }
            U[out_base + a * 4 + b] = sum;
        }
    }
}

// Transform each 4x4 input tile: V = B^T d B.
// V layout is [N, tile, transform_element, input_channel].
__global__ void transform_input_kernel(
    const float* __restrict__ x,
    float* __restrict__ V,
    int64_t n,
    int64_t cin,
    int64_t h,
    int64_t w,
    int64_t tiles_h,
    int64_t tiles_w) {
    const int64_t tiles = tiles_h * tiles_w;
    const int64_t total = n * tiles * cin;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t c = idx % cin;
    const int64_t tile = (idx / cin) % tiles;
    const int64_t batch = idx / (cin * tiles);
    const int64_t ty = tile / tiles_w;
    const int64_t tx = tile % tiles_w;
    const int64_t y0 = ty * 2;
    const int64_t x0 = tx * 2;

    const float Bt[4][4] = {
        {1.f, 0.f, -1.f, 0.f},
        {0.f, 1.f, 1.f, 0.f},
        {0.f, -1.f, 1.f, 0.f},
        {0.f, 1.f, 0.f, -1.f}
    };

    float d[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t iy = y0 + i;
            const int64_t ix = x0 + j;
            d[i * 4 + j] = (iy < h && ix < w)
                ? x[((batch * cin + c) * h + iy) * w + ix]
                : 0.f;
        }
    }

    float tmp[16];
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum += Bt[a][i] * d[i * 4 + j];
            }
            tmp[a * 4 + j] = sum;
        }
    }

    const int64_t v_base = ((batch * tiles + tile) * 16) * cin + c;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum += tmp[a * 4 + j] * Bt[b][j];
            }
            V[v_base + (a * 4 + b) * cin] = sum;
        }
    }
}

// Multiply transformed tiles and filters, reducing over input channels.
__global__ void winograd_product_kernel(
    const float* __restrict__ V,
    const float* __restrict__ U,
    float* __restrict__ M,
    int64_t n,
    int64_t cin,
    int64_t cout,
    int64_t tiles) {
    const int64_t total = n * tiles * cout * 16;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int alpha = idx % 16;
    const int64_t oc = (idx / 16) % cout;
    const int64_t tile = (idx / (16 * cout)) % tiles;
    const int64_t batch = idx / (16 * cout * tiles);

    float sum = 0.f;
    const int64_t v_base = ((batch * tiles + tile) * 16 + alpha) * cin;
    const int64_t u_base = (oc * cin) * 16 + alpha;
    for (int64_t ic = 0; ic < cin; ++ic) {
        sum += V[v_base + ic] * U[u_base + ic * 16];
    }
    M[idx] = sum;
}

// Inverse-transform, add bias, reduce channels, and apply nested tanh.
__global__ void inverse_post_kernel(
    const float* __restrict__ M,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t n,
    int64_t cout,
    int64_t oh,
    int64_t ow,
    int64_t tiles_h,
    int64_t tiles_w) {
    const int64_t total = n * oh * ow;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t ox = idx % ow;
    const int64_t oy = (idx / ow) % oh;
    const int64_t batch = idx / (ow * oh);

    const int64_t ty = oy / 2;
    const int64_t tx = ox / 2;
    const int64_t tile = ty * tiles_w + tx;
    const int ry = oy & 1;
    const int rx = ox & 1;

    const float At[2][4] = {
        {1.f, 1.f, 1.f, 0.f},
        {0.f, 1.f, -1.f, -1.f}
    };

    float min_value = 0.f;
    for (int64_t oc = 0; oc < cout; ++oc) {
        const int64_t base =
            ((batch * tiles_h * tiles_w + tile) * cout + oc) * 16;
        float value = 0.f;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                value += At[ry][a] * M[base + a * 4 + b] * At[rx][b];
            }
        }
        value += bias[oc];

        if (oc == 0 || value < min_value || isnan(value)) {
            min_value = value;
        }
    }

    out[idx] = tanhf(tanhf(min_value));
}

torch::Tensor winograd_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected x[N,C,H,W], weight[O,C,3,3], and bias[O]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(weight.size(2) == 3 && weight.size(3) == 3,
                "Winograd path requires a 3x3 filter");
    TORCH_CHECK(weight.size(1) == x.size(1) &&
                bias.size(0) == weight.size(0),
                "channel dimensions do not match");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t cin = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t cout = weight.size(0);
    const int64_t oh = h - 2;
    const int64_t ow = w - 2;
    TORCH_CHECK(oh >= 0 && ow >= 0, "input must be at least 3x3");

    auto out = torch::empty({n, 1, oh, ow}, x.options());
    if (n == 0 || oh == 0 || ow == 0) return out;

    const int64_t tiles_h = (oh + 1) / 2;
    const int64_t tiles_w = (ow + 1) / 2;
    const int64_t tiles = tiles_h * tiles_w;

    auto U = torch::empty({cout, cin, 16}, x.options());
    auto V = torch::empty({n, tiles, 16, cin}, x.options());
    auto M = torch::empty({n, tiles, cout, 16}, x.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t weight_work = cin * cout;
    transform_weights_kernel<<<
        static_cast<unsigned int>((weight_work + THREADS - 1) / THREADS),
        THREADS, 0, stream>>>(
            weight.data_ptr<float>(), U.data_ptr<float>(), cin, cout);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t input_work = n * tiles * cin;
    transform_input_kernel<<<
        static_cast<unsigned int>((input_work + THREADS - 1) / THREADS),
        THREADS, 0, stream>>>(
            x.data_ptr<float>(), V.data_ptr<float>(),
            n, cin, h, w, tiles_h, tiles_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t product_work = n * tiles * cout * 16;
    winograd_product_kernel<<<
        static_cast<unsigned int>((product_work + THREADS - 1) / THREADS),
        THREADS, 0, stream>>>(
            V.data_ptr<float>(), U.data_ptr<float>(), M.data_ptr<float>(),
            n, cin, cout, tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    inverse_post_kernel<<<
        static_cast<unsigned int>((n * oh * ow + THREADS - 1) / THREADS),
        THREADS, 0, stream>>>(
            M.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
            n, cout, oh, ow, tiles_h, tiles_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_WINOGRAD_EXT = None


def _get_winograd_extension():
    global _WINOGRAD_EXT
    if _WINOGRAD_EXT is None:
        _WINOGRAD_EXT = load_inline(
            name="winograd_bias_min_tanh_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["winograd_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _WINOGRAD_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        if self.conv.kernel_size != (3, 3):
            raise ValueError("This Winograd implementation requires kernel_size=3.")
        if (
            self.conv.stride != (1, 1)
            or self.conv.padding != (0, 0)
            or self.conv.dilation != (1, 1)
            or self.conv.groups != 1
        ):
            raise ValueError(
                "This Winograd implementation requires default Conv2d settings."
            )

    def forward(self, x):
        conv = self.conv
        return _get_winograd_extension().winograd_post(
            x, conv.weight, conv.bias
        )
