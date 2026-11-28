import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

NB = 2  # samples per chunk: 2 * 8.4 MB conv output stays L2-resident (40 MB L2)

epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// conv_nd: NDHWC chunk [NB, D, H, W, C]; add/out: full NCDHW tensors, already offset to chunk.
// Computes t = conv + bias[c] + add; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
__global__ void epi_chunk_kernel(const float* __restrict__ conv_nd,
                                 const float* __restrict__ bias,
                                 const float* __restrict__ add,
                                 float* __restrict__ out,
                                 int64_t C, int64_t S) {
    __shared__ float tile[32][33];  // [spatial][channel], padded to avoid bank conflicts
    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;   // 0..7
    const int ty = threadIdx.y;   // 0..31

    // ---- Load phase: vectorized read of NDHWC conv chunk (channels contiguous) ----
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

    // ---- Store phase: NCDHW (spatial contiguous), float4; streaming hints keep conv in L2 ----
    {
        const int64_t c = c0 + ty;
        const int64_t s = s0 + 4 * tx;
        if (s < S && c < C) {
            const int64_t idx = (n * C + c) * S + s;
            const float b = __ldg(bias + c);
            const float4 a = __ldcs(reinterpret_cast<const float4*>(add + idx));
            const float av[4] = {a.x, a.y, a.z, a.w};
            float ov[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float t = tile[4 * tx + k][ty] + b + av[k];
                const float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
                ov[k] = t * t * r * (1.0f / 6.0f);
            }
            float4 o;
            o.x = ov[0]; o.y = ov[1]; o.z = ov[2]; o.w = ov[3];
            __stcs(reinterpret_cast<float4*>(out + idx), o);
        }
    }
}

void epi_chunk_cuda(torch::Tensor conv, torch::Tensor add, torch::Tensor bias,
                    torch::Tensor out, int64_t n0) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5, "5D tensors required");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d), "conv must be NDHWC");
    TORCH_CHECK(add.is_contiguous() && out.is_contiguous() && bias.is_contiguous(),
                "add/out/bias must be contiguous");
    TORCH_CHECK(out.sizes() == add.sizes(), "out/add shape mismatch");

    const int64_t NBc = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(n0 >= 0 && n0 + NBc <= add.size(0), "chunk out of range");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(C % 4 == 0 && S % 4 == 0, "C and S must be divisible by 4");

    const int64_t off = n0 * C * S;  // multiple of 4 floats -> 16-byte aligned
    const float* add_p = add.data_ptr<float>() + off;
    float* out_p = out.data_ptr<float>() + off;

    dim3 block(8, 32);  // 256 threads
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)NBc);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    epi_chunk_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(), bias.data_ptr<float>(), add_p, out_p, C, S);
}
"""

epi_cpp_src = ("void epi_chunk_cuda(torch::Tensor conv, torch::Tensor add, "
               "torch::Tensor bias, torch::Tensor out, int64_t n0);")

fused_ext = load_inline(
    name="fused_epi_chunk_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["epi_chunk_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (cuDNN dgrad, NDHWC) executed in batch chunks of NB samples.
    Each chunk's conv output is consumed by the fused vectorized epilogue while still
    L2-resident, so the intermediate is not re-read from DRAM. Output is a single
    preallocated NCDHW tensor (no concatenation copy).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        torch.backends.cudnn.benchmark = True
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        add = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        w = self.conv_transpose.weight
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        N = x_cl.size(0)
        assert N % NB == 0
        out = torch.empty(add.shape, dtype=add.dtype, device=add.device)
        for n0 in range(0, N, NB):
            conv = F.conv_transpose3d(x_cl[n0:n0 + NB], w, None,
                                      self.conv_transpose.stride,
                                      self.conv_transpose.padding,
                                      self.conv_transpose.output_padding)
            conv = conv.contiguous(memory_format=torch.channels_last_3d)
            fused_ext.epi_chunk_cuda(conv, add, bias, out, n0)
            del conv  # lets the caching allocator reuse the same L2-resident block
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
