import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor cores for cuDNN convolutions and let cuDNN autotune.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# NHWC fused kernel: per-pixel min over channels of (y[pix, c] + bias[c]),
# followed by tanh(tanh(.)). Writes directly into a caller-provided output
# view so no extra copy is needed per chunk.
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

torch::Tensor fused_min_bias_tanh2_nhwc_out_cuda(torch::Tensor y, torch::Tensor bias,
                                                 torch::Tensor out) {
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
    TORCH_CHECK(out.numel() == npix, "fused_min_bias_tanh2_nhwc: out has wrong number of elements");
    if (npix == 0) return out;

    const int C4 = (int)(C / 4);
    const int block = 256;
    const int grid = (int)((npix + block - 1) / block);

    // Launches on the current stream, which respects torch.cuda.stream(...) contexts.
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
    "torch::Tensor fused_min_bias_tanh2_nhwc_out_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_nhwc_out_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)

# Images per pipeline chunk. A chunk's conv output is ~8.3 MB, so a small ring
# of chunk buffers stays resident in the A100's 40 MB L2.
CHUNK = 2


class ModelNew(nn.Module):
    """
    Convolution (TF32 tensor cores, channels_last) followed by the fused
    channel-wise min + bias + double tanh kernel. The batch is processed in
    L2-sized chunks: the conv runs on one stream and the reduction on another,
    so each chunk's intermediate is reduced while still in L2 and the
    memory-bound reduction overlaps the tensor-bound convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops
        self.conv_stream = torch.cuda.Stream()
        self.red_stream = torch.cuda.Stream()

    def forward(self, x):
        N, _, H, W = x.shape
        k = self.conv.kernel_size[0]
        Ho, Wo = H - k + 1, W - k + 1

        # One-time layout conversions on the main stream. Slicing the batch
        # dimension of a channels_last tensor keeps it channels_last contiguous,
        # so per-chunk inputs need no copy.
        x_cl = x.contiguous(memory_format=torch.channels_last)
        weight = self.conv.weight.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=x.dtype)

        main = torch.cuda.current_stream()
        self.conv_stream.wait_stream(main)
        self.red_stream.wait_stream(main)

        # These main-stream tensors are consumed on conv_stream; keep the
        # allocator from recycling them early.
        x_cl.record_stream(self.conv_stream)
        weight.record_stream(self.conv_stream)

        for i in range(0, N, CHUNK):
            xc = x_cl[i:i + CHUNK]
            with torch.cuda.stream(self.conv_stream):
                y = F.conv2d(xc, weight, None)
                # channels_last [n,C,H,W] -> [n,H,W,C] is already contiguous;
                # .contiguous() is a no-op in that case and a safe copy otherwise.
                y = y.permute(0, 2, 3, 1).contiguous()
            # Reduction for this chunk waits only for conv work enqueued so far.
            self.red_stream.wait_stream(self.conv_stream)
            with torch.cuda.stream(self.red_stream):
                self.fused.fused_min_bias_tanh2_nhwc_out_cuda(y, bias, out[i:i + CHUNK])
            # y was allocated on conv_stream but is read on red_stream; keep the
            # allocator from recycling it before the reduction finishes.
            y.record_stream(self.red_stream)

        main.wait_stream(self.red_stream)
        main.wait_stream(self.conv_stream)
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
