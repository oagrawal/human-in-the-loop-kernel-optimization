```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused ConvTranspose3d (k=3, s=2, p=1, op=1, Cin=32, Cout=64, 16^3 -> 32^3)
# + bias + add + hardswish-style product, using WMMA TF32 tensor cores.
#
# Parity decomposition: output o = 2q + p per dimension.
#   p = 0 : one tap  k=1, input i = q
#   p = 1 : two taps k=0 (i = q+1) and k=2 (i = q); out-of-range i is masked to 0.
# Block = (64-position tile of one (n, pd, ph) class, both pw classes sequentially).
# Each warp owns one 16-position M-tile (one qh row) and all 64 output channels.
# The fp32 accumulator is written to shared memory in [co][m] order, then each
# thread applies bias + add + t*hardswish(t) and writes NCDHW output.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

constexpr int CIN  = 32;
constexpr int COUT = 64;
constexpr int DIN  = 16;
constexpr int DOUT = 32;
constexpr int XLD  = 72;   // padded leading dim of Xs [ci][m]
constexpr int WLD  = 72;   // padded leading dim of Ws [ci][co]
constexpr int CLD  = 68;   // padded leading dim of Cs [co][m]

// w: [Cin][Cout][3][3][3]  ->  wp: [27][Cin][Cout], tap = kd*9 + kh*3 + kw
__global__ void prepack_w_kernel(const float* __restrict__ w, float* __restrict__ wp) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < CIN * COUT * 27) {
        int k    = e % 27;
        int rest = e / 27;
        int co   = rest % COUT;
        int ci   = rest / COUT;
        wp[(k * CIN + ci) * COUT + co] = w[e];
    }
}

// grid = (64 tiles, N, 4 parity pairs (pd,ph)), block = 128 threads (4 warps)
__global__ void __launch_bounds__(128)
fused_convT_epi_kernel(const float* __restrict__ x,
                       const float* __restrict__ wp,
                       const float* __restrict__ bias,
                       const float* __restrict__ add,
                       float* __restrict__ out,
                       int N)
{
    __shared__ __align__(128) float buf[4608];   // Xs/Ws, reused as Cs in epilogue
    float* Xs = buf;
    float* Ws = buf + CIN * XLD;
    float* Cs = buf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int tile = blockIdx.x;                 // 64 tiles of 64 q-positions
    const int n    = blockIdx.y;
    // heavy classes first for better tail behavior
    const int pdph = (blockIdx.z == 0) ? 3 : (blockIdx.z == 1) ? 1 : (blockIdx.z == 2) ? 2 : 0;
    const int pd = pdph >> 1;
    const int ph = pdph & 1;
    const int qd  = tile >> 2;                   // 0..15
    const int qh0 = (tile & 3) * 4;              // rows qh0..qh0+3

    for (int pw = 0; pw < 2; ++pw) {
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) wmma::fill_fragment(acc[nt], 0.0f);

        const int ntd = pd ? 2 : 1;
        const int nth = ph ? 2 : 1;
        const int ntw = pw ? 2 : 1;

        for (int a = 0; a < ntd; ++a)
        for (int b = 0; b < nth; ++b)
        for (int c = 0; c < ntw; ++c) {
            const int kd = pd ? (a == 0 ? 0 : 2) : 1;
            const int dd = (pd && a == 0) ? 1 : 0;
            const int kh = ph ? (b == 0 ? 0 : 2) : 1;
            const int dh = (ph && b == 0) ? 1 : 0;
            const int kw = pw ? (c == 0 ? 0 : 2) : 1;
            const int dw = (pw && c == 0) ? 1 : 0;
            const int tap = (kd * 3 + kh) * 3 + kw;

            // Stage x tile: Xs[ci][m], m = mh*16 + mw, input index q + delta (masked)
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e  = tid + i * 128;
                const int ci = e >> 6;
                const int m  = e & 63;
                const int id = qd + dd;
                const int ih = qh0 + (m >> 4) + dh;
                const int iw = (m & 15) + dw;
                float v = 0.0f;
                if (id < DIN && ih < DIN && iw < DIN) {
                    v = __ldg(x + (((size_t)n * CIN + ci) * DIN + id) * (DIN * DIN)
                              + ih * DIN + iw);
                }
                Xs[ci * XLD + m] = wmma::__float_to_tf32(v);
            }

            // Stage weight tile: Ws[ci][co]
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e  = tid + i * 128;
                const int ci = e >> 6;
                const int co = e & 63;
                Ws[ci * WLD + co] = wmma::__float_to_tf32(__ldg(wp + (tap * CIN + ci) * COUT + co));
            }
            __syncthreads();

            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> af;
                wmma::load_matrix_sync(af, Xs + kc * 8 * XLD + warp * 16, XLD);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
                    wmma::load_matrix_sync(bf, Ws + kc * 8 * WLD + nt * 16, WLD);
                    wmma::mma_sync(acc[nt], af, bf, acc[nt]);
                }
            }
            __syncthreads();
        }

        // Epilogue: accumulators -> Cs[co][m] (smem), then scatter to NCDHW
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::store_matrix_sync(Cs + nt * 16 * CLD + warp * 16, acc[nt], CLD, wmma::mem_col_major);
        }
        __syncthreads();

        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const int e  = tid + i * 128;
            const int co = e >> 6;
            const int m  = e & 63;
            const int qh = qh0 + (m >> 4);
            const int od = 2 * qd + pd;
            const int oh = 2 * qh + ph;
            const int ow = 2 * (m & 15) + pw;
            const size_t idx = ((((size_t)n * COUT + co) * DOUT + od) * DOUT + oh) * DOUT + ow;
            const float t = Cs[co * CLD + m] + __ldg(bias + co) + __ldg(add + idx);
            const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
            out[idx] = t * t * r * (1.0f / 6.0f);
        }
        __syncthreads();
    }
}

torch::Tensor fused_convT_epi_cuda(torch::Tensor x, torch::Tensor weight,
                                   torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda() && add.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous() && add.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 5 && x.size(1) == CIN && x.size(2) == DIN &&
                x.size(3) == DIN && x.size(4) == DIN, "x must be [N,32,16,16,16]");
    TORCH_CHECK(weight.numel() == CIN * COUT * 27, "weight must be [32,64,3,3,3]");
    TORCH_CHECK(bias.numel() == COUT, "bias must have 64 elements");

    const int64_t N = x.size(0);
    TORCH_CHECK(add.numel() == N * COUT * DOUT * DOUT * DOUT, "add shape mismatch");

    auto wp  = torch::empty({27, (int64_t)CIN, (int64_t)COUT}, weight.options());
    auto out = torch::empty({N, (int64_t)COUT, (int64_t)DOUT, (int64_t)DOUT, (int64_t)DOUT},
                            x.options());

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    prepack_w_kernel<<<(CIN * COUT * 27 + 255) / 256, 256, 0, stream>>>(
        weight.data_ptr<float>(), wp.data_ptr<float>());

    dim3 grid(64, (unsigned)N, 4);
    fused_convT_epi_kernel<<<grid, 128, 0, stream>>>(
        x.data_ptr<float>(), wp.data_ptr<float>(), bias.data_ptr<float>(),
        add.data_ptr<float>(), out.data_ptr<float>(), (int)N);

    return out;
}
"""

cpp_src = (
    "torch::Tensor fused_convT_epi_cuda(torch::Tensor x, torch::Tensor weight, "
    "torch::Tensor bias, torch::Tensor add);"
)

fused_ext = load_inline(
    name="fused_convT_epi_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_convT_epi_cuda"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d + bias + add + t*hardswish(t), fused into one custom kernel.
    The transposed convolution is computed per parity class with WMMA TF32 tensor
    cores, and the epilogue runs in registers/shared memory before the single
    NCDHW write, so the 1 GB conv intermediate never reaches DRAM.
    """
    def __init__(self,