import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# TF32 tensor cores for cuDNN convolutions; autotune once for the fixed shape.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define MAX_C4 64

// Per-pixel min over channels of (y[pix,c] + bias[c]), followed by tanh(tanh(.)).
// y is a contiguous [npix, C] NHWC buffer, read as float4 vectors.
__global__ void min_bias_tanh2_nhwc_kernel(const float4* __restrict__ y,
                                           const float4* __restrict__ bias4,
                                           float* __restrict__ out,
                                           int C4, int npix) {
    __shared__ float4 b_s[MAX_C4];
    if (threadIdx.x < C4) {
        b_s[threadIdx.x] = bias4[threadIdx.x];
    }
    __syncthreads();

    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= npix) return;

    const float4* row = y + (size_t)pix * C4;
    float m0 = INFINITY, m1 = INFINITY, m2 = INFINITY, m3 = INFINITY;

    #pragma unroll 4
    for (int k = 0; k < C4; ++k) {
        float4 v = __ldg(row + k);
        float4 b = b_s[k];
        m0 = fminf(m0, v.x + b.x);
        m1 = fminf(m1, v.y + b.y);
        m2 = fminf(m2, v.z + b.z);
        m3 = fminf(m3, v.w + b.w);
    }

    float m = fminf(fminf(m0, m1), fminf(m2, m3));
    out[pix] = tanhf(tanhf(m));
}

// Writes the result for one batch tile into `out`, which must be a contiguous
// [N_tile, 1, H, W] float32 view (a batch slice of a contiguous tensor).
void min_bias_tanh2_nhwc_into_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "min_bias_tanh2_nhwc_into: all tensors must be CUDA tensors");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32 && bias.scalar_type() == torch::kFloat32 &&
                out.scalar_type() == torch::kFloat32,
                "min_bias_tanh2_nhwc_into: all tensors must be float32");
    TORCH_CHECK(y.is_contiguous(), "min_bias_tanh2_nhwc_into: y must be contiguous in NHWC order");
    TORCH_CHECK(bias.is_contiguous(), "min_bias_tanh2_nhwc_into: bias must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "min_bias_tanh2_nhwc_into: out must be contiguous");
    TORCH_CHECK(y.dim() == 4, "min_bias_tanh2_nhwc_into: y must be 4D [N,H,W,C]");

    int64_t N = y.size(0), H = y.size(1), W = y.size(2), C = y.size(3);
    TORCH_CHECK(bias.numel() == C, "min_bias_tanh2_nhwc_into: bias size must match channels");
    TORCH_CHECK(C % 4 == 0, "min_bias_tanh2_nhwc_into: C must be divisible by 4");
    TORCH_CHECK(C / 4 <= MAX_C4, "min_bias_tanh2_nhwc_into: C too large for shared-memory bias");

    int64_t npix = N * H * W;
    TORCH_CHECK(out.numel() == npix, "min_bias_tanh2_nhwc_into: out numel must equal N*H*W");
    if (npix == 0) return;

    const int C4 = (int)(C / 4);
    const int block = 256;
    const int grid = (int)((npix + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nhwc_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C4, (int)npix);
}
"""

fused_cpp_source = (
    "void min_bias_tanh2_nhwc_into_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc_tiled",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["min_bias_tanh2_nhwc_into_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (TF32 cuDNN, NHWC) followed by a fused channel-min + bias + double tanh.
    The batch is processed in tiles so each conv-output tile (~16.5 MB) is consumed by the
    fused kernel while it is still likely resident in L2, instead of making a full DRAM
    round trip for the 530 MB intermediate.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops
        self.tile_n = 4  # ~16.8 MB input tile + ~16.5 MB output tile fit in the 40 MB L2

    def forward(self, x):
        N, _, H, W = x.shape
        kh, kw = self.conv.kernel_size
        Ho, Wo = H - kh + 1, W - kw + 1

        weight = self.conv.weight.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=x.dtype)

        for i in range(0, N, self.tile_n):
            j = min(i + self.tile_n, N)
            # Producer: channels_last conversion of this input tile.
            xt = x[i:j].contiguous(memory_format=torch.channels_last)
            # cuDNN NHWC convolution; bias is applied inside the fused kernel.
            yt = F.conv2d(xt, weight, None)
            # channels_last [n,c,h,w] permuted to [n,h,w,c] is already contiguous (no copy).
            yt = yt.permute(0, 2, 3, 1).contiguous()
            # Consumer: reads yt (L2-resident) and writes directly into the output slice.
            self.fused.min_bias_tanh2_nhwc_into_cuda(yt, bias, out[i:j])

        return out


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
