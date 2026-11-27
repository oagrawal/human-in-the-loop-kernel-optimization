import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor conv_min_tanh_cuda(torch::Tensor x,
                                 torch::Tensor weight,
                                 torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

__global__ void pack_weights_kernel(const float* weight, float* packed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 144 * 64) {
        int k = idx / 64;
        int oc = idx % 64;
        packed[idx] = weight[oc * 144 + k];
    }
}

__global__ void conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ packed_weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int total_pixels,
    int height,
    int width,
    int out_height,
    int out_width) {

    __shared__ __align__(32) float sA[32 * 8];
    __shared__ __align__(32) float sB[8 * 64];
    __shared__ __align__(32) float sC[32 * 64];
    __shared__ float sMin[32 * 4];

    const int warp = threadIdx.x >> 5;
    const int m_tile = warp >> 2;
    const int n_tile = warp & 3;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k_base = 0; k_base < 144; k_base += 8) {
        for (int idx = threadIdx.x; idx < 32 * 8; idx += blockDim.x) {
            const int row = idx / 8;
            const int kk = idx & 7;
            const int m = blockIdx.x * 32 + row;
            float value = 0.0f;

            if (m < total_pixels) {
                const int pixels_per_batch = out_height * out_width;
                const int batch = m / pixels_per_batch;
                const int pixel = m - batch * pixels_per_batch;
                const int oy = pixel / out_width;
                const int ox = pixel - oy * out_width;

                const int k = k_base + kk;
                const int ic = k / 9;
                const int kh = (k % 9) / 3;
                const int kw = k % 3;
                const int iy = oy + kh;
                const int ix = ox + kw;

                value = x[((batch * 16 + ic) * height + iy) * width + ix];
            }
            sA[idx] = wmma::__float_to_tf32(value);
        }

        for (int idx = threadIdx.x; idx < 8 * 64; idx += blockDim.x) {
            const int k = k_base + idx / 64;
            const int oc = idx & 63;
            sB[idx] = wmma::__float_to_tf32(packed_weight[k * 64 + oc]);
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, sA + m_tile * 16 * 8, 8);
        wmma::load_matrix_sync(b_frag, sB + n_tile * 16, 64);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(
        sC + m_tile * 16 * 64 + n_tile * 16,
        acc, 64, wmma::mem_row_major);
    __syncthreads();

    // Each group of four threads reduces 16 output channels for one pixel.
    const int tid = threadIdx.x;
    if (tid < 32 * 4) {
        const int row = tid / 4;
        const int channel_group = tid & 3;
        float mn = CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int oc = channel_group * 16 + i;
            mn = fminf(mn, sC[row * 64 + oc] + bias[oc]);
        }
        sMin[row * 4 + channel_group] = mn;
    }

    __syncthreads();

    if (tid < 32) {
        const int m = blockIdx.x * 32 + tid;
        if (m < total_pixels) {
            float mn = fminf(
                fminf(sMin[tid * 4], sMin[tid * 4 + 1]),
                fminf(sMin[tid * 4 + 2], sMin[tid * 4 + 3]));
            output[m] = tanhf(tanhf(mn));
        }
    }
}

torch::Tensor conv_min_tanh_cuda(torch::Tensor x,
                                 torch::Tensor weight,
                                 torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "All inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "All inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "Expected NCHW input and OIHW weights");
    TORCH_CHECK(x.size(1) == 16 && weight.size(0) == 64 &&
                weight.size(1) == 16 && weight.size(2) == 3 &&
                weight.size(3) == 3,
                "This kernel expects a 16-to-64-channel 3x3 convolution");

    const int batch = static_cast<int>(x.size(0));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    const int total_pixels = batch * out_height * out_width;

    auto output = torch::empty(
        {batch, 1, out_height, out_width}, x.options());
    auto packed_weight = torch::empty({144, 64}, weight.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    pack_weights_kernel<<<36, 256, 0, stream>>>(
        weight.data_ptr<float>(), packed_weight.data_ptr<float>());

    const int blocks = (total_pixels + 31) / 32;
    conv_min_tanh_kernel<<<blocks, 256, 0, stream>>>(
        x.data_ptr<float>(),
        packed_weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        height,
        width,
        out_height,
        out_width);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_conv_min_tanh = load_inline(
    name="implicit_gemm_conv_min_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_min_tanh_cuda"],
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
        return _conv_min_tanh.conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
