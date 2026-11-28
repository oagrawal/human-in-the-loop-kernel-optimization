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

// Channels-last (NHWC) input: the C channel values of each pixel are contiguous.
// One thread per pixel p = n*H*W + hw. Each thread streams its C-vector as
// float4 chunks, keeps four running minima in registers, then applies the
// (bias-added) min reduction and tanh(tanh(.)) once per pixel.
// tanh is monotonic, so min_c tanh(tanh(v_c)) == tanh(tanh(min_c v_c)).
__global__ void fused_bias_min_tanh_cl_kernel(const float4* __restrict__ y4,
                                              const float4* __restrict__ bias4,
                                              float* __restrict__ out,
                                              int C4, int total_pixels) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_pixels) return;

    const float4* row = y4 + (size_t)p * C4;

    float4 m = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
    #pragma unroll 4
    for (int c4 = 0; c4 < C4; ++c4) {
        float4 v = row[c4];
        float4 b = __ldg(&bias4[c4]);
        m.x = fminf(m.x, v.x + b.x);
        m.y = fminf(m.y, v.y + b.y);
        m.z = fminf(m.z, v.z + b.z);
        m.w = fminf(m.w, v.w + b.w);
    }

    float r = fminf(fminf(m.x, m.y), fminf(m.z, m.w));
    // out chunk is [n_c,1,H,W] contiguous, so index p == n_local*H*W + hw.
    out[p] = tanh2(r);
}

// Writes into a preallocated output slice `out` ([n_c,1,H,W], contiguous).
torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be in channels-last (NHWC) memory format");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous(),
                "out must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    TORCH_CHECK(C % 4 == 0, "channel count must be divisible by 4");
    TORCH_CHECK(out.numel() == (int64_t)N * H * W, "out has wrong number of elements");

    const int total_pixels = N * H * W;
    const int C4 = C / 4;

    if (total_pixels == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = (total_pixels + BLOCK - 1) / BLOCK;

    fused_bias_min_tanh_cl_kernel<<<blocks, BLOCK, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C4, total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = ("torch::Tensor fused_bias_min_tanh_cl(torch::Tensor y, torch::Tensor bias, "
           "torch::Tensor out);")

_fused_ext = load_inline(
    name="fused_bias_min_tanh_cl_chunked_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_cl"],
    verbose=False,
)

_CHUNK_BYTES = 16 << 20  # target size of one conv output chunk (fits in A100 L2)


class ModelNew(nn.Module):
    """
    Batch-chunked pipeline: each chunk of the batch runs conv (channels-last, cuDNN)
    followed immediately by a fused CUDA reduction kernel computing
    min over channels of (conv + bias), then tanh(tanh(.)). The conv output chunk
    stays L2-resident between the conv and the reduction.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # TF32 tensor-core math for cuDNN convolutions; benchmark mode picks the
        # fastest algorithm for the fixed chunk shapes.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)  # single layout copy
        N, _, Hin, Win = x.shape
        kh, kw = self.conv.kernel_size
        Hout = Hin - kh + 1
        Wout = Win - kw + 1
        C = self.conv.out_channels

        weight = self.conv.weight
        bias = self.conv.bias.contiguous()

        # Size chunks so one conv output slice is ~16 MB.
        chunk_n = max(1, _CHUNK_BYTES // (C * Hout * Wout * 4))

        out = torch.empty((N, 1, Hout, Wout), device=x.device, dtype=torch.float32)

        for i in range(0, N, chunk_n):
            j = min(N, i + chunk_n)
            y_c = F.conv2d(x[i:j], weight, None)
            y_c = y_c.contiguous(memory_format=torch.channels_last)  # no-op when cuDNN returns NHWC
            _fused_ext.fused_bias_min_tanh_cl(y_c, bias, out[i:j])

        return out
