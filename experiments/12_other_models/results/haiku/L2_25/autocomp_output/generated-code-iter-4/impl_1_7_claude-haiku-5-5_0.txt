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

#define WARPS_PER_BLOCK 8
#define THREADS (WARPS_PER_BLOCK * 32)

__device__ __forceinline__ float tanh2(float m) {
    return tanhf(tanhf(m));
}

// NHWC (channels_last) fused reduction:
//   out[pix] = tanh(tanh(min_c(y[pix, c] + bias[c])))
// The physical buffer is y[pix * C + c], so the C channels of one pixel are contiguous.
// One warp handles one output pixel; lane l scans channels l, l+32, ...
// Each warp load touches a contiguous run of C floats, so global reads are coalesced.
__global__ void min_bias_tanh_nhwc_kernel(const float* __restrict__ y,
                                          const float* __restrict__ bias,
                                          float* __restrict__ out,
                                          int C, int npix) {
    extern __shared__ float sbias[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sbias[i] = bias[i];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pix = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (pix >= npix) return;  // whole warp returns together (same pix for all lanes)

    const float* base = y + (size_t)pix * C;

    float m = INFINITY;
    #pragma unroll 4
    for (int c = lane; c < C; c += 32) {
        m = fminf(m, base[c] + sbias[c]);
    }

    // Warp-level min reduction across the 32 lanes.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fminf(m, __shfl_down_sync(0xffffffffu, m, off));
    }

    if (lane == 0) {
        out[pix] = tanh2(m);
    }
}

torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == torch::kFloat32,
                "y must be a CUDA float32 tensor");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must be in channels_last (NHWC) contiguous memory format");
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == torch::kFloat32,
                "bias must be a contiguous CUDA float32 tensor");
    TORCH_CHECK(y.dim() == 4, "y must be 4-D [N, C, H, W]");
    TORCH_CHECK(bias.numel() == y.size(1), "bias size must match channel count");

    const int N = y.size(0);
    const int C = y.size(1);
    const int H = y.size(2);
    const int W = y.size(3);
    const int npix = N * H * W;

    // Output has C_out = 1, so NCHW and NHWC layouts coincide.
    auto out = torch::empty({N, 1, H, W}, y.options());
    if (npix == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const size_t smem = (size_t)C * sizeof(float);
    const int blocks = (npix + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    min_bias_tanh_nhwc_kernel<<<blocks, THREADS, smem, stream>>>(
        y.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, npix);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

cpp_src = "torch::Tensor fused_bias_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);"

_fused_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_min_tanh_nhwc"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution run in channels_last (NHWC) so cuDNN's native tensor-core layout is used
    and no output layout transpose is needed. Followed by a fused custom CUDA kernel that
    computes: min over channels of (conv + bias), then tanh(tanh(.)).
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Store weights in channels_last once, so no per-call weight conversion.
        self.conv = self.conv.to(memory_format=torch.channels_last)
        # TF32 tensor-core cuDNN convolutions (FP32 storage and accumulation);
        # benchmark mode selects the fastest algorithm for this fixed shape.
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(x, self.conv.weight, None)  # output stays channels_last
        return _fused_ext.fused_bias_min_tanh_nhwc(y, self.conv.bias.contiguous())
