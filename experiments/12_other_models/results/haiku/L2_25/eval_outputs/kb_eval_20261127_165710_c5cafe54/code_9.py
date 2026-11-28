import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused kernel: 3x3 valid convolution (16 -> 64 channels) computed as an implicit GEMM
# on TF32 tensor cores (WMMA), followed by the channel-wise min of (conv + bias)
# and tanh(tanh(.)) in the epilogue. The 64-channel conv output never leaves on-chip memory.
#
# Block tile: 8x8 output pixels (M = 64) x 64 output channels (N = 64), one image per blockIdx.z.
# GEMM reduction: K = Cin*3*3 = 144, consumed in k-steps of 8 (WMMA m16n16k8 tf32).
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

constexpr int TILE   = 8;
constexpr int IN_H   = 256;
constexpr int IN_W   = 256;
constexpr int OUT_H  = 254;
constexpr int OUT_W  = 254;
constexpr int CIN    = 16;
constexpr int COUT   = 64;
constexpr int KDIM   = 144;      // CIN * 3 * 3
constexpr int BS_LD  = 72;       // padded leading dim of Bs (K x N)
constexpr int AS_LD  = 12;       // padded leading dim of As (M x K-step)
constexpr int CS_LD  = 68;       // padded leading dim of Cs (M x N)

// Shared memory layout (floats):
//   Xs : 16*10*10      = 1600
//   Bs : 144*72        = 10368
//   As : 64*12         = 768
//   Cs : 64*68         = 4352
constexpr int XS_FLOATS = CIN * 10 * 10;
constexpr int BS_FLOATS = KDIM * BS_LD;
constexpr int AS_FLOATS = 64 * AS_LD;
constexpr int CS_FLOATS = 64 * CS_LD;
constexpr int SMEM_BYTES = (XS_FLOATS + BS_FLOATS + AS_FLOATS + CS_FLOATS) * sizeof(float);

__global__ void __launch_bounds__(256)
fused_conv_min_tanh2_kernel(const float* __restrict__ x,
                            const float* __restrict__ w,
                            const float* __restrict__ bias,
                            float* __restrict__ out) {
    extern __shared__ __align__(128) float smem[];
    float* Xs = smem;
    float* Bs = Xs + XS_FLOATS;
    float* As = Bs + BS_FLOATS;
    float* Cs = As + AS_FLOATS;

    const int tid = threadIdx.x;
    const int n   = blockIdx.z;
    const int oh0 = blockIdx.y * TILE;
    const int ow0 = blockIdx.x * TILE;

    // 1) Load the 10x10 input halo for all 16 input channels (zero-fill out of bounds).
    for (int idx = tid; idx < XS_FLOATS; idx += 256) {
        int cin = idx / 100;
        int rem = idx - cin * 100;
        int r = rem / 10;
        int c = rem - r * 10;
        int ih = oh0 + r;
        int iw = ow0 + c;
        float v = 0.f;
        if (ih < IN_H && iw < IN_W)
            v = x[(((size_t)n * CIN + cin) * IN_H + ih) * IN_W + iw];
        Xs[idx] = v;
    }

    // 2) Load the full weight matrix transposed: Bs[k][c] = w[c*144 + k].
    for (int idx = tid; idx < COUT * KDIM; idx += 256) {
        int c = idx / KDIM;
        int k = idx - c * KDIM;
        Bs[k * BS_LD + c] = w[idx];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int rb   = warp >> 1;          // row block of 16 pixels (0..3)
    const int cb0  = (warp & 1) * 2;     // first of two channel blocks (0 or 2)

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    // 3) Main loop over K in steps of 8.
    for (int k0 = 0; k0 < KDIM; k0 += 8) {
        // Gather A tile: As[m][kk] = input value for pixel m and reduction index k0+kk.
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int m  = idx >> 3;
            int kk = idx & 7;
            int k  = k0 + kk;
            int cin = k / 9;
            int r9  = k - cin * 9;
            int kh  = r9 / 3;
            int kw  = r9 - kh * 3;
            int ph  = m >> 3;
            int pw  = m & 7;
            As[m * AS_LD + kk] = Xs[cin * 100 + (ph + kh) * 10 + (pw + kw)];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b0;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b1;

        wmma::load_matrix_sync(a_frag, As + rb * 16 * AS_LD, AS_LD);
        wmma::load_matrix_sync(b0, Bs + k0 * BS_LD + (cb0 + 0) * 16, BS_LD);
        wmma::load_matrix_sync(b1, Bs + k0 * BS_LD + (cb0 + 1) * 16, BS_LD);

        #pragma unroll
        for (int i = 0; i < a_frag.num_elements; ++i)
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
        #pragma unroll
        for (int i = 0; i < b0.num_elements; ++i)
            b0.x[i] = wmma::__float_to_tf32(b0.x[i]);
        #pragma unroll
        for (int i = 0; i < b1.num_elements; ++i)
            b1.x[i] = wmma::__float_to_tf32(b1.x[i]);

        wmma::mma_sync(acc0, a_frag, b0, acc0);
        wmma::mma_sync(acc1, a_frag, b1, acc1);
        __syncthreads();
    }

    // 4) Epilogue: stage accumulators to smem, then reduce over channels per pixel.
    wmma::store_matrix_sync(Cs + (rb * 16) * CS_LD + (cb0 + 0) * 16, acc0, CS_LD, wmma::mem_row_major);
    wmma::store_matrix_sync(Cs + (rb * 16) * CS_LD + (cb0 + 1) * 16, acc1, CS_LD, wmma::mem_row_major);
    __syncthreads();

    if (tid < 64) {
        const int ph = tid >> 3;
        const int pw = tid & 7;
        const float* row = Cs + tid * CS_LD;
        float m = INFINITY;
        #pragma unroll 8
        for (int c = 0; c < COUT; ++c) {
            m = fminf(m, row[c] + __ldg(bias + c));
        }
        float t = tanhf(tanhf(m));
        int oh = oh0 + ph;
        int ow = ow0 + pw;
        if (oh < OUT_H && ow < OUT_W) {
            out[((size_t)n * OUT_H + oh) * OUT_W + ow] = t;
        }
    }
}

torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda(), "fused_conv_min_tanh2: x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "fused_conv_min_tanh2: w must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "fused_conv_min_tanh2: b must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: x must be float32");
    TORCH_CHECK(w.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: w must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "fused_conv_min_tanh2: b must be float32");
    TORCH_CHECK(x.is_contiguous(), "fused_conv_min_tanh2: x must be contiguous");
    TORCH_CHECK(w.is_contiguous(), "fused_conv_min_tanh2: w must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "fused_conv_min_tanh2: b must be contiguous");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CIN && x.size(2) == IN_H && x.size(3) == IN_W,
                "fused_conv_min_tanh2: x must be [N,16,256,256]");
    TORCH_CHECK(w.dim() == 4 && w.size(0) == COUT && w.size(1) == CIN &&
                w.size(2) == 3 && w.size(3) == 3,
                "fused_conv_min_tanh2: w must be [64,16,3,3]");
    TORCH_CHECK(b.numel() == COUT, "fused_conv_min_tanh2: b must have 64 elements");

    const int64_t N = x.size(0);
    auto out = torch::empty({N, 1, OUT_H, OUT_W}, x.options());
    if (N == 0) return out;

    cudaError_t attr_err = cudaFuncSetAttribute(
        fused_conv_min_tanh2_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        SMEM_BYTES);
    TORCH_CHECK(attr_err == cudaSuccess, "cudaFuncSetAttribute failed");

    dim3 grid((OUT_W + TILE - 1) / TILE, (OUT_H + TILE - 1) / TILE, (unsigned int)N);
    dim3 block(256);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_conv_min_tanh2_kernel<<<grid, block, SMEM_BYTES, stream>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>());

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fused_conv_min_tanh2 kernel launch failed: ",
                cudaGetErrorString(err));
    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_conv_min_tanh2_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
)

fused_ops = load_inline(
    name="fused_conv_min_tanh2_tf32",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_min_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (3x3, valid) followed by channel-wise min of (conv + bias) and tanh(tanh(.)).
    The convolution runs as a TF32 tensor-core implicit GEMM inside a single fused kernel
    whose epilogue performs the channel reduction, so the full conv output is never materialized.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        return self.fused.fused_conv_min_tanh2_cuda(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
