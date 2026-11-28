import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor cores for cuDNN convolutions and let cuDNN autotune
# its algorithm choice. All chunks have identical shapes, so the autotuned
# choice is cached and reused for every chunk.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# NHWC fused kernel: per-pixel min over channels of (y[pix, c] + bias[c]),
# followed by tanh(tanh(.)). Writes into a caller-provided contiguous output
# slice so that the batch can be processed in L2-sized tiles.
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define MAX_C4 64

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

torch::Tensor fused_min_bias_tanh2_nhwc_into(torch::Tensor y, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2_nhwc: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2_nhwc: bias must be a CUDA tensor");
    TORCH_CHECK(out.is_cuda(), "fused_min_bias_tanh2_nhwc: out must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2_nhwc: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2_nhwc: bias must be float32");
    TORCH_CHECK(out.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2_nhwc: out must be float32");
    TORCH_CHECK(y.is_contiguous(), "fused_min_bias_tanh2_nhwc: y must be contiguous in NHWC order");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2_nhwc: bias must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "fused_min_bias_tanh2_nhwc: out must be contiguous");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2_nhwc: y must be 4D [N,H,W,C]");

    int64_t N = y.size(0);
    int64_t H = y.size(1);
    int64_t W = y.size(2);
    int64_t C = y.size(3);

    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2_nhwc: bias size must match channels");
    TORCH_CHECK(C % 4 == 0, "fused_min_bias_tanh2_nhwc: C must be divisible by 4");
    TORCH_CHECK(C / 4 <= MAX_C4, "fused_min_bias_tanh2_nhwc: C too large for shared-memory bias");

    int64_t npix = N * H * W;
    TORCH_CHECK(out.numel() == npix, "fused_min_bias_tanh2_nhwc: out numel must equal N*H*W");
    if (npix == 0) return out;

    const int C4 = (int)(C / 4);
    const int block = 256;
    const int grid = (int)((npix + block - 1) / block);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_nhwc_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(y.data_ptr<float>()),
        reinterpret_cast<const float4*>(bias.data_ptr<float>()),
        out.data_ptr<float>(),
        C4, (int)npix);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_min_bias_tanh2_nhwc_into(torch::Tensor y, torch::Tensor bias, torch::Tensor out);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc_tiled",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_nhwc_into"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (TF32 tensor cores via cuDNN, channels_last NHWC path), then a fused
    channel-wise min with bias add and double tanh (custom NHWC CUDA kernel).
    The batch is processed in tiles of CB images so that each tile's conv output
    stays L2-resident until the fused min kernel consumes it.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.chunk = 1

    def forward(self, x):
        N, C, H, W = x.shape
        Hout = H - self.kernel_size + 1
        Wout = W - self.kernel_size + 1

        out = torch.empty((N, 1, Hout, Wout), device=x.device, dtype=torch.float32)

        # Weight and bias are prepared once per forward, outside the tile loop.
        weight = self.conv.weight.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()

        CB = self.chunk
        for i in range(0, N, CB):
            xc = x[i:i + CB].contiguous(memory_format=torch.channels_last)
            yc = F.conv2d(xc, weight, None)  # bias folded into the fused min kernel
            # channels_last [n,C,H,W] permuted to [n,H,W,C] is already contiguous;
            # .contiguous() is a no-op in that case.
            yp = yc.permute(0, 2, 3, 1).contiguous()
            self.fused.fused_min_bias_tanh2_nhwc_into(yp, bias, out[i:i + CB])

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
