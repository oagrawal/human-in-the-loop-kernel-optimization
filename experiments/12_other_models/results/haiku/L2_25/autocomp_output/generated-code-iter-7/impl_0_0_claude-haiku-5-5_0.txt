import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Enable TF32 tensor cores for cuDNN convolutions and let cuDNN autotune.
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# NHWC fused kernel: per-pixel min over channels of (y[pix, c] + bias[c]),
# followed by tanh(tanh(.)). Writes directly into a preallocated output slice.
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

torch::Tensor fused_min_bias_tanh2_nhwc_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out) {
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
    "torch::Tensor fused_min_bias_tanh2_nhwc_cuda(torch::Tensor y, torch::Tensor bias, torch::Tensor out);"
)

fused_ops = load_inline(
    name="fused_min_bias_tanh2_nhwc_streams",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_min_bias_tanh2_nhwc_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)

CHUNKS = 4


class ModelNew(nn.Module):
    """
    Convolution (TF32 cuDNN, channels_last) followed by a fused channel-wise min
    with bias add and double tanh (custom NHWC CUDA kernel). The batch is split
    into chunks: the NCHW->channels_last conversion of the next chunk runs on a
    side stream and overlaps with the convolution and fused kernel of the current
    chunk.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused = fused_ops
        self.side = None

    def forward(self, x):
        N, _, H, W = x.shape
        assert N % CHUNKS == 0, "batch size must be divisible by CHUNKS"
        cs = N // CHUNKS

        cur = torch.cuda.current_stream()
        if self.side is None:
            self.side = torch.cuda.Stream(device=x.device)
        side = self.side
        # Side stream must see the input produced on the current stream.
        side.wait_stream(cur)

        weight = self.conv.weight.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()
        kh, kw = self.conv.kernel_size
        Ho, Wo = H - kh + 1, W - kw + 1
        out = torch.empty((N, 1, Ho, Wo), device=x.device, dtype=x.dtype)

        def stage(i):
            with torch.cuda.stream(side):
                xi = x[i * cs:(i + 1) * cs].contiguous(memory_format=torch.channels_last)
                ev = torch.cuda.Event()
                ev.record(side)
            return xi, ev

        pending = stage(0)
        for i in range(CHUNKS):
            xi, ev = pending
            # Issue staging for the next chunk before consuming the current one.
            if i + 1 < CHUNKS:
                pending = stage(i + 1)
            # Main stream waits only for this chunk's layout conversion.
            cur.wait_event(ev)
            # Keep the side-stream allocation alive until main stream is done with it.
            xi.record_stream(cur)

            y = F.conv2d(xi, weight, None)  # bias applied inside the fused kernel
            y = y.permute(0, 2, 3, 1).contiguous()  # already contiguous, no copy
            self.fused.fused_min_bias_tanh2_nhwc_cuda(y, bias, out[i * cs:(i + 1) * cs])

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
