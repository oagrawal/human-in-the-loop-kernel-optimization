import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused epilogue with 128-bit vectorized global accesses.
# t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# conv: NDHWC (channels-last) conv output chunk, add/out: NCDHW contiguous chunks.
# The out buffer is preallocated; the kernel writes directly into the given slice.
epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void nhwc_to_nchw_epi_v4_kernel(const float* __restrict__ conv_nd,  // NDHWC
                                           const float* __restrict__ bias,
                                           const float* __restrict__ add,      // NCDHW
                                           float* __restrict__ out,            // NCDHW
                                           int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [spatial][channel], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..31

    // ---- Load phase: vectorized read of NDHWC conv (channels contiguous) ----
    {
        const int64_t s = s0 + ty;
        const int64_t c = c0 + 4 * tx;
        if (s < S && c < C) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                                   conv_nd + (n * S + s) * C + c));
            tile[ty][4 * tx + 0] = v.x;
            tile[ty][4 * tx + 1] = v.y;
            tile[ty][4 * tx + 2] = v.z;
            tile[ty][4 * tx + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- Store phase: vectorized read of add / write of out (spatial contiguous) ----
    {
        const int64_t c = c0 + ty;
        const int64_t s = s0 + 4 * tx;
        if (s < S && c < C) {
            const int64_t idx = (n * C + c) * S + s;
            const float b = __ldg(bias + c);
            const float4 a = __ldg(reinterpret_cast<const float4*>(add + idx));

            float ov[4];
            const float av[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float t = tile[4 * tx + k][ty] + b + av[k];
                const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
                ov[k] = t * t * r * (1.0f / 6.0f);
            }
            float4 o;
            o.x = ov[0];
            o.y = ov[1];
            o.z = ov[2];
            o.w = ov[3];
            *reinterpret_cast<float4*>(out + idx) = o;
        }
    }
}

void fused_nhwc_epi_v4_cuda(torch::Tensor conv, torch::Tensor add,
                            torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5,
                "conv, add and out must be 5D");
    TORCH_CHECK(conv.sizes() == add.sizes() && conv.sizes() == out.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d contiguous (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t D = conv.size(2);
    const int64_t H = conv.size(3);
    const int64_t W = conv.size(4);
    const int64_t S = D * H * W;

    TORCH_CHECK(bias.numel() == C, "bias must have C_out elements");
    TORCH_CHECK(C % 4 == 0, "C must be divisible by 4 for float4 access");
    TORCH_CHECK(S % 4 == 0, "S = D*H*W must be divisible by 4 for float4 access");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16) == 0, "conv must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(add.data_ptr()) % 16) == 0, "add must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out must be 16-byte aligned");

    dim3 block(8, 32);  // 256 threads
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    nhwc_to_nchw_epi_v4_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        C, S);
}
"""

epi_cpp_src = ("void fused_nhwc_epi_v4_cuda(torch::Tensor conv, torch::Tensor add, "
               "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_nhwc_epi_v4_pipe_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["fused_nhwc_epi_v4_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (channels-last, cuDNN) pipelined over K batch chunks:
      - dgrad for chunk i+1 runs on conv_stream
      - fused vectorized epilogue for chunk i runs on epi_stream
    Epilogue: t = conv + bias + add -> t * hardswish(t), contiguous NCDHW output.
    """
    NUM_CHUNKS = 4

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        torch.backends.cudnn.benchmark = True
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity
        self.conv_stream = torch.cuda.Stream()
        self.epi_stream = torch.cuda.Stream()

    def forward(self, x, add_input):
        cur = torch.cuda.current_stream()
        N, _, Din, Hin, Win = x.shape
        Cout = self.conv_transpose.out_channels
        k = self.conv_transpose.kernel_size
        s = self.conv_transpose.stride
        p = self.conv_transpose.padding
        op = self.conv_transpose.output_padding
        Dout = (Din - 1) * s[0] - 2 * p[0] + (k[0] - 1) + op[0] + 1
        Hout = (Hin - 1) * s[1] - 2 * p[1] + (k[1] - 1) + op[1] + 1
        Wout = (Win - 1) * s[2] - 2 * p[2] + (k[2] - 1) + op[2] + 1

        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        add_c = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        weight = self.conv_transpose.weight

        out = torch.empty((N, Cout, Dout, Hout, Wout), device=x.device, dtype=x.dtype)

        # Side streams wait for the inputs to be ready on the current stream.
        self.conv_stream.wait_stream(cur)
        self.epi_stream.wait_stream(cur)

        K = self.NUM_CHUNKS
        nc = N // K
        for i in range(K):
            lo, hi = i * nc, (i + 1) * nc
            with torch.cuda.stream(self.conv_stream):
                conv = F.conv_transpose3d(x_cl[lo:hi], weight, None,
                                          self.conv_transpose.stride,
                                          self.conv_transpose.padding,
                                          self.conv_transpose.output_padding)
                conv = conv.contiguous(memory_format=torch.channels_last_3d)
                ev = torch.cuda.Event()
                ev.record(self.conv_stream)
            with torch.cuda.stream(self.epi_stream):
                self.epi_stream.wait_event(ev)
                fused_ext.fused_nhwc_epi_v4_cuda(conv, add_c[lo:hi], bias, out[lo:hi])
                conv.record_stream(self.epi_stream)

        cur.wait_stream(self.conv_stream)
        cur.wait_stream(self.epi_stream)
        return out


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)


def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda()]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
