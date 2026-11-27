import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_implicit_conv_cpp = r"""
torch::Tensor implicit_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_implicit_conv_cuda = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int kCin = 16;
constexpr int kCout = 64;
constexpr int kKernel = 3;
constexpr int kK = kCin * kKernel * kKernel;
constexpr int kMmaM = 16;
constexpr int kMmaN = 16;
constexpr int kMmaK = 8;
constexpr int kMTiles = 4;
constexpr int kRowsPerCTA = kMmaM * kMTiles;
constexpr int kWarps = 4;

__global__ void implicit_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int height,
    int width,
    int out_height,
    int out_width,
    int64_t spatial_size) {
    using namespace nvcuda;

    const int warp_id = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int64_t batch = blockIdx.y;
    const int64_t spatial_base =
        static_cast<int64_t>(blockIdx.x) * kRowsPerCTA;

    __shared__ __align__(32) float a_hi[kRowsPerCTA * kMmaK];
    __shared__ __align__(32) float a_lo[kRowsPerCTA * kMmaK];
    __shared__ __align__(32) float b_hi[kWarps * kMmaK * kMmaN];
    __shared__ __align__(32) float b_lo[kWarps * kMmaK * kMmaN];
    __shared__ __align__(32) float accum_out[kWarps * kMTiles * kMmaM * kMmaN];

    wmma::fragment<wmma::accumulator, kMmaM, kMmaN, kMmaK, float>
        accum[kMTiles];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        wmma::fill_fragment(accum[mt], 0.0f);
    }

    const int k_chunks = (kK + kMmaK - 1) / kMmaK;
    for (int kb = 0; kb < k_chunks; ++kb) {
        // Load the input patch tile, with each row representing one output
        // position and each column representing one reduction element.
        for (int idx = tid; idx < kRowsPerCTA * kMmaK; idx += blockDim.x) {
            const int local_row = idx / kMmaK;
            const int kk = idx % kMmaK;
            const int reduction = kb * kMmaK + kk;
            float value = 0.0f;

            const int64_t spatial = spatial_base + local_row;
            if (spatial < spatial_size && reduction < kK) {
                const int channel = reduction / 9;
                const int kernel_pos = reduction % 9;
                const int ky = kernel_pos / 3;
                const int kx = kernel_pos % 3;
                const int oy = static_cast<int>(spatial / out_width);
                const int ox = static_cast<int>(spatial % out_width);
                const int64_t input_index =
                    batch * (static_cast<int64_t>(kCin) * height * width) +
                    static_cast<int64_t>(channel) * height * width +
                    static_cast<int64_t>(oy + ky) * width + (ox + kx);
                value = x[input_index];
            }

            const float hi = __float_to_tf32(value);
            a_hi[idx] = hi;
            a_lo[idx] = value - hi;
        }

        // Load one output-channel tile per warp.
        for (int idx = tid; idx < kWarps * kMmaK * kMmaN; idx += blockDim.x) {
            const int group = idx / (kMmaK * kMmaN);
            const int within = idx % (kMmaK * kMmaN);
            const int kk = within / kMmaN;
            const int n = within % kMmaN;
            const int reduction = kb * kMmaK + kk;
            float value = 0.0f;

            if (reduction < kK) {
                const int channel = reduction / 9;
                const int kernel_pos = reduction % 9;
                const int oc = group * kMmaN + n;
                const int64_t weight_index =
                    (static_cast<int64_t>(oc) * kCin + channel) * 9 +
                    kernel_pos;
                value = weight[weight_index];
            }

            const float hi = __float_to_tf32(value);
            b_hi[idx] = hi;
            b_lo[idx] = value - hi;
        }

        __syncthreads();

        const float* warp_b_hi = b_hi + warp_id * kMmaK * kMmaN;
        const float* warp_b_lo = b_lo + warp_id * kMmaK * kMmaN;

        wmma::fragment<wmma::matrix_b, kMmaM, kMmaN, kMmaK,
                       wmma::precision::tf32, wmma::row_major> b_hi_frag;
        wmma::fragment<wmma::matrix_b, kMmaM, kMmaN, kMmaK,
                       wmma::precision::tf32, wmma::row_major> b_lo_frag;
        wmma::load_matrix_sync(b_hi_frag, warp_b_hi, kMmaN);
        wmma::load_matrix_sync(b_lo_frag, warp_b_lo, kMmaN);

        #pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const float* tile_a_hi = a_hi + mt * kMmaM * kMmaK;
            const float* tile_a_lo = a_lo + mt * kMmaM * kMmaK;

            wmma::fragment<wmma::matrix_a, kMmaM, kMmaN, kMmaK,
                           wmma::precision::tf32, wmma::row_major> a_hi_frag;
            wmma::fragment<wmma::matrix_a, kMmaM, kMmaN, kMmaK,
                           wmma::precision::tf32, wmma::row_major> a_lo_frag;
            wmma::load_matrix_sync(a_hi_frag, tile_a_hi, kMmaK);
            wmma::load_matrix_sync(a_lo_frag, tile_a_lo, kMmaK);

            // Split-TF32 approximation: high*high, high*residual, and
            // residual*high. The residual*residual term is negligible here.
            wmma::mma_sync(accum[mt], a_hi_frag, b_hi_frag, accum[mt]);
            wmma::mma_sync(accum[mt], a_hi_frag, b_lo_frag, accum[mt]);
            wmma::mma_sync(accum[mt], a_lo_frag, b_hi_frag, accum[mt]);
        }

        __syncthreads();
    }

    // Store the four output-channel tiles in shared memory.
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        float* destination =
            accum_out + (warp_id * kMTiles + mt) * kMmaM * kMmaN;
        wmma::store_matrix_sync(
            destination, accum[mt], kMmaN, wmma::mem_row_major);
    }
    __syncthreads();

    // Reduce across all 64 channels, add bias, and apply tanh twice.
    if (tid < kRowsPerCTA) {
        const int local_row = tid;
        const int mt = local_row / kMmaM;
        const int row_in_tile = local_row % kMmaM;
        const int64_t spatial = spatial_base + local_row;

        if (spatial < spatial_size) {
            float min_value = CUDART_INF_F;
            #pragma unroll
            for (int group = 0; group < kWarps; ++group) {
                const float* tile =
                    accum_out + (group * kMTiles + mt) * kMmaM * kMmaN +
                    row_in_tile * kMmaN;
                #pragma unroll
                for (int n = 0; n < kMmaN; ++n) {
                    const int channel = group * kMmaN + n;
                    const float value = tile[n] + bias[channel];
                    min_value = value < min_value ? value : min_value;
                }
            }

            const float value = tanhf(tanhf(min_value));
            out[batch * spatial_size + spatial] = value;
        }
    }
}

} // namespace

torch::Tensor implicit_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "unexpected input dimensions");
    TORCH_CHECK(x.size(1) == kCin && weight.size(0) == kCout &&
                weight.size(1) == kCin && weight.size(2) == kKernel &&
                weight.size(3) == kKernel && bias.size(0) == kCout,
                "this implicit-GEMM kernel expects 16 input and 64 output channels with a 3x3 kernel");

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int batch = static_cast<int>(x.size(0));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    TORCH_CHECK(out_height > 0 && out_width > 0, "input is too small");

    const int64_t spatial_size = static_cast<int64_t>(out_height) * out_width;
    auto out = torch::empty({batch, 1, out_height, out_width}, x.options());

    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + 63) / 64),
        static_cast<unsigned int>(batch));
    constexpr int threads = 128;
    implicit_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        height,
        width,
        out_height,
        out_width,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_implicit_conv = load_inline(
    name="implicit_conv_split_tf32_min_tanh",
    cpp_sources=_implicit_conv_cpp,
    cuda_sources=_implicit_conv_cuda,
    functions=["implicit_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _implicit_conv.implicit_conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
