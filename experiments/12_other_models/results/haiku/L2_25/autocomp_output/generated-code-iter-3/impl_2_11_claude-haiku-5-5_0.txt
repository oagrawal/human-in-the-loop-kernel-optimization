import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <math.h>

#define BLOCK 256

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// Vectorized path (H*W % 4 == 0).
// Each thread owns 4 consecutive spatial pixels (float4) of one sample n.
__global__ void fused_bias_min_tanh_vec4_kernel(const float4* __restrict__ y4,
                                                const float* __restrict__ bias,
                                                float4* __restrict__ out4,
                                                int C, int HW4, int total4) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;

    int n  = idx / HW4;
    int p4 = idx - n * HW4;
    const float4* base = y4 + (size_t)n * C * HW4 + p4;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 4
    for (int c = 0; c < C; ++c) {
        float4 v = base[(size_t)c * HW4];
        float b = sbias[c];
        m.x = fminf(m.x, v.x + b);
        m.y = fminf(m.y, v.y + b);
        m.z = fminf(m.z, v.z + b);
        m.w = fminf(m.w, v.w + b);
    }

    float4 r;
    r.x = tanh2(m.x);
    r.y = tanh2(m.y);
    r.z = tanh2(m.z);
    r.w = tanh2(m.w);
    out4[idx] = r;
}

// Scalar path for arbitrary H*W.
__global__ void fused_bias_min_tanh_scalar_kernel(const float* __restrict__ y,
                                                  const float* __restrict__ bias,
                                                  float* __restrict__ out,
                                                  int C, int HW, int total) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int n = idx / HW;
    int p = idx - n * HW;
    const float* base = y + (size_t)n * C * HW + p;

    float m = INFINITY;
    #pragma unroll 8
    for (int c = 0; c < C; ++c) {
        m = fminf(m, base[(size_t)c * HW] + sbias[c]);
    }
    out[idx] = tanh2(m);
}

torch::Tensor fused_bias_min_tanh(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.scalar_type() == torch::kFloat32,
                "y must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int HW = H * W;
    const int total = N * HW;

    auto out = torch::empty({N, 1, H, W}, y.options());
    if (total == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const size_t smem = (size_t)C * sizeof(float);

    if (HW % 4 == 0) {
        const int HW4 = HW / 4;
        const int total4 = N * HW4;
        const int blocks = (total4 + BLOCK - 1) / BLOCK;
        fused_bias_min_tanh_vec4_kernel<<<blocks, BLOCK, smem, stream>>>(
            reinterpret_cast<const float4*>(y.data_ptr<float>()),
            bias.data_ptr<float>(),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            C, HW4, total4);
    } else {
        const int blocks = (total + BLOCK - 1) / BLOCK;
        fused_bias_min_tanh_scalar_kernel<<<blocks, BLOCK, smem, stream>>>(
            y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
            C, HW, total);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// im2col for stride 1, padding 0.
// x: [N, C, H, W] -> cols: [N, K, P], K = C*KH*KW, P = OH*OW.
// Thread index maps to (n, k, p) with p fastest, so consecutive threads
// read consecutive ow (consecutive x addresses) and write consecutive cols.
__global__ void im2col_kernel(const float* __restrict__ x,
                              float* __restrict__ cols,
                              int N, int C, int H, int W,
                              int KH, int KW, int OH, int OW) {
    const int P  = OH * OW;
    const int K  = C * KH * KW;
    const int KK = KH * KW;
    const long long total = (long long)N * K * P;
    const long long stride = (long long)gridDim.x * blockDim.x;

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int p  = (int)(idx % P);
        const long long nk = idx / P;
        const int k  = (int)(nk % K);
        const int n  = (int)(nk / K);

        const int ci  = k / KK;
        const int rem = k - ci * KK;
        const int kh  = rem / KW;
        const int kw  = rem - kh * KW;

        const int oh = p / OW;
        const int ow = p - oh * OW;

        const long long xi =
            (((long long)n * C + ci) * H + (oh + kh)) * W + (ow + kw);
        cols[idx] = x[xi];
    }
}

// Full forward: im2col -> TF32 batched GEMM -> min over channels of (conv + bias) -> tanh(tanh(.))
torch::Tensor conv_bias_min_tanh(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32,
                "x must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.scalar_type() == torch::kFloat32,
                "weight must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(x.dim() == 4, "x must be 4-D [N, C, H, W]");
    TORCH_CHECK(weight.dim() == 4, "weight must be 4-D [Cout, Cin, KH, KW]");
    TORCH_CHECK(weight.size(1) == x.size(1), "weight Cin must match input channels");

    const int N    = x.size(0);
    const int C    = x.size(1);
    const int H    = x.size(2);
    const int W    = x.size(3);
    const int Cout = weight.size(0);
    const int KH   = weight.size(2);
    const int KW   = weight.size(3);
    const int OH   = H - KH + 1;
    const int OW   = W - KW + 1;
    const int P    = OH * OW;
    const int K    = C * KH * KW;

    TORCH_CHECK(OH > 0 && OW > 0, "kernel larger than input");

    auto cols = torch::empty({N, K, P}, x.options());

    const long long total = (long long)N * K * P;
    if (total > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        int blocks = (int)((total + BLOCK - 1) / BLOCK);
        if (blocks > 65535 * 16) blocks = 65535 * 16;
        im2col_kernel<<<blocks, BLOCK, 0, stream>>>(
            x.data_ptr<float>(), cols.data_ptr<float>(),
            N, C, H, W, KH, KW, OH, OW);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Enable TF32 Tensor Core math for cuBLAS GEMMs.
    at::globalContext().setAllowTF32CuBLAS(true);

    // [Cout, K] x [N, K, P] -> [N, Cout, P]
    auto y = at::matmul(weight.view({Cout, K}), cols)
                 .contiguous()
                 .view({N, Cout, OH, OW});

    return fused_bias_min_tanh(y, bias);
}
"""

cpp_src = "torch::Tensor conv_bias_min_tanh(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

_fused_ext = load_inline(
    name="conv_bias_min_tanh_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["conv_bias_min_tanh"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution (stride 1, padding 0) implemented as im2col + TF32 GEMM,
    followed by a fused CUDA kernel computing:
    min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_ext.conv_bias_min_tanh(
            x.contiguous(), self.conv.weight.contiguous(), self.conv.bias.contiguous()
        )
