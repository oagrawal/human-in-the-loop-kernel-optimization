import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor-core convolutions and let cuDNN autotune the algorithm for the real shape.
# Autotuning runs on the first forward call (warmup).
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# Number of samples processed per chunk. The chunk's conv output (~33 MB) stays
# resident in the A100's 40 MB L2 between the conv write and the min kernel read.
CHUNK = 2

# Fused kernel on channels_last (NHWC) input, writing into a caller-provided output:
#   out[n,0,p] = tanh(tanh(min_c(y[n,p,c] + bias[c])))
#
# Coalesced mapping for C = 64:
#   - each pixel has 16 float4 chunks (16 bytes each), contiguous in NHWC memory
#   - 16 consecutive lanes read one pixel, so a warp reads 2 contiguous pixels (512 B)
#   - a 256-thread block covers 16 consecutive pixels (contiguous 4 KB of y)
#   - the per-pixel min across the 16 lanes is reduced with warp shuffles
#     (xor offsets 8,4,2,1 never cross the 16-lane half-warp boundary)
#   - out-of-range pixels contribute +INF via a predicate (no early return),
#     so the full warp mask stays valid for __shfl_xor_sync
fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math.h>

#define CHANNELS 64
#define VEC_PER_PIX (CHANNELS / 4)      // 16 float4 chunks per pixel
#define PIX_PER_BLOCK 16                // 256 threads / 16 lanes per pixel

__global__ void min_bias_tanh2_coalesced_kernel(const float* __restrict__ y,
                                                const float* __restrict__ bias,
                                                float* __restrict__ out,
                                                int total) {
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;          // 8 warps per block
    const int chunk = lane & 15;                 // float4 index within the pixel
    const int pix   = blockIdx.x * PIX_PER_BLOCK + warp * 2 + (lane >> 4);

    float4 b = reinterpret_cast<const float4*>(bias)[chunk];
    float m = INFINITY;
    if (pix < total) {
        float4 v = reinterpret_cast<const float4*>(y)[(size_t)pix * VEC_PER_PIX + chunk];
        m = fminf(fminf(fminf(v.x + b.x, v.y + b.y),
                        fminf(v.z + b.z, v.w + b.w)), m);
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }

    if (chunk == 0 && pix < total) {
        out[pix] = tanhf(tanhf(m));
    }
}

void fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(y.is_cuda(), "fused_min_bias_tanh2: y must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "fused_min_bias_tanh2: bias must be a CUDA tensor");
    TORCH_CHECK(out.is_cuda(), "fused_min_bias_tanh2: out must be a CUDA tensor");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: bias must be float32");
    TORCH_CHECK(out.scalar_type() == torch::kFloat32, "fused_min_bias_tanh2: out must be float32");
    TORCH_CHECK(y.dim() == 4, "fused_min_bias_tanh2: y must be 4D [N,C,H,W]");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "fused_min_bias_tanh2: y must be channels_last (NHWC) contiguous");
    TORCH_CHECK(bias.is_contiguous(), "fused_min_bias_tanh2: bias must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "fused_min_bias_tanh2: out must be contiguous");

    int64_t N = y.size(0);
    int64_t C = y.size(1);
    int64_t H = y.size(2);
    int64_t W = y.size(3);
    TORCH_CHECK(C == CHANNELS, "fused_min_bias_tanh2: C must be 64");
    TORCH_CHECK(bias.numel() == C, "fused_min_bias_tanh2: bias size must match channels");
    TORCH_CHECK(out.dim() == 4 && out.size(0) == N && out.size(1) == 1 &&
                out.size(2) == H && out.size(3) == W,
                "fused_min_bias_tanh2: out must have shape [N,1,H,W]");

    int64_t total = N * H * W;
    if (total == 0) return;

    const int block = 256;
    const int grid = (int)((total + PIX_PER_BLOCK - 1) / PIX_PER_BLOCK);

    auto stream = at::cuda::getCurrentCUDAStream();
    min_bias_tanh2_coalesced_kernel<<<grid, block, 0, stream>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        (int)total);
}
"""

fused_cpp_source = (
    "void fused_min_bias_tanh2_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_coalesced_chunked",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Convolution (TF32 tensor cores, channels_last, cuDNN autotuned) executed in
    batch chunks so each chunk's intermediate stays L2-resident, followed by a
    fused channel-wise min with bias add and double tanh written directly into
    the preallocated output.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        w = self.conv.weight.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        N, _, H, W = x.shape
        Ho = H - self.conv.kernel_size[0] + 1
        Wo = W - self.conv.kernel_size[1] + 1
        out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=torch.float32)
        for s in range(0, N, CHUNK):
            xc = x[s:s + CHUNK]  # dim-0 slice keeps NHWC contiguity
            # Bias-free conv; bias is applied inside the fused min kernel.
            yc = F.conv2d(xc, w, None).contiguous(memory_format=torch.channels_last)
            self.fused.fused_min_bias_tanh2_cuda(yc, bias, out[s:s + CHUNK])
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
