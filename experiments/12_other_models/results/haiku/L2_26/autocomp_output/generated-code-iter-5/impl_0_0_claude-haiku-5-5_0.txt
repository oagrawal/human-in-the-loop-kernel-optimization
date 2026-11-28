import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Batch-chunked fused epilogue. conv_chunk is the NDHWC (channels-last) output of
# conv_transpose3d for batches [n0, n0+nc). Each chunk is small enough to stay in L2,
# so the epilogue reads it from cache rather than DRAM.
# out/add are full NCDHW contiguous tensors; the kernel writes slice [n0, n0+nc).
epi_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void chunk_epi_v4_kernel(const float* __restrict__ conv_nd,  // [nc][S][C] NDHWC chunk
                                    const float* __restrict__ bias,
                                    const float* __restrict__ add,      // [N][C][S]
                                    float* __restrict__ out,            // [N][C][S]
                                    int64_t n0, int64_t C, int64_t S) {
    __shared__ float tile[32][33];

    const int64_t nl = blockIdx.z;          // local batch index inside chunk
    const int64_t n  = n0 + nl;             // global batch index
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;             // 0..7
    const int ty = threadIdx.y;             // 0..31

    // Load: vectorized read of the channels-last conv chunk (channels contiguous)
    {
        const int64_t s = s0 + ty;
        const int64_t c = c0 + 4 * tx;
        if (s < S && c < C) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                                   conv_nd + (nl * S + s) * C + c));
            tile[ty][4 * tx + 0] = v.x;
            tile[ty][4 * tx + 1] = v.y;
            tile[ty][4 * tx + 2] = v.z;
            tile[ty][4 * tx + 3] = v.w;
        }
    }
    __syncthreads();

    // Store: vectorized read of add / write of out (spatial contiguous)
    {
        const int64_t c = c0 + ty;
        const int64_t s = s0 + 4 * tx;
        if (s < S && c < C) {
            const int64_t idx = (n * C + c) * S + s;
            const float b = __ldg(bias + c);
            const float4 a = __ldg(reinterpret_cast<const float4*>(add + idx));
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
            *reinterpret_cast<float4*>(out + idx) = o;
        }
    }
}

void fused_chunk_epi_cuda(torch::Tensor conv_chunk, torch::Tensor add,
                          torch::Tensor bias, torch::Tensor out, int64_t n0) {
    TORCH_CHECK(conv_chunk.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv_chunk.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 required");
    TORCH_CHECK(conv_chunk.dim() == 5 && add.dim() == 5 && out.dim() == 5, "5D tensors required");
    TORCH_CHECK(conv_chunk.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv chunk must be channels-last-3d contiguous");
    TORCH_CHECK(add.is_contiguous() && out.is_contiguous() && bias.is_contiguous(),
                "add/out/bias must be contiguous");
    TORCH_CHECK(add.sizes() == out.sizes(), "add/out shape mismatch");

    const int64_t nc = conv_chunk.size(0);
    const int64_t C  = conv_chunk.size(1);
    const int64_t S  = conv_chunk.size(2) * conv_chunk.size(3) * conv_chunk.size(4);
    TORCH_CHECK(n0 + nc <= add.size(0), "chunk exceeds batch");
    TORCH_CHECK(conv_chunk.size(1) == add.size(1), "channel mismatch");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(C % 4 == 0 && S % 4 == 0, "C and S must be multiples of 4");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(conv_chunk.data_ptr()) % 16) == 0, "conv not 16B aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(add.data_ptr()) % 16) == 0, "add not 16B aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0, "out not 16B aligned");

    dim3 block(8, 32);
    dim3 grid((unsigned)((S + 31) / 32), (unsigned)((C + 31) / 32), (unsigned)nc);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    chunk_epi_v4_kernel<<<grid, block, 0, stream>>>(
        conv_chunk.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        n0, C, S);
}
"""

epi_cpp_src = ("void fused_chunk_epi_cuda(torch::Tensor conv_chunk, torch::Tensor add, "
               "torch::Tensor bias, torch::Tensor out, int64_t n0);")

fused_ext = load_inline(
    name="fused_chunk_epi_ext",
    cpp_sources=epi_cpp_src,
    cuda_sources=epi_cuda_src,
    functions=["fused_chunk_epi_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

CHUNK_N = 2  # 2 samples x 8.4 MB conv output = ~16.8 MB, fits in the A100's 40 MB L2


class ModelNew(nn.Module):
    """
    ConvTranspose3d over batch chunks. Each chunk's channels-last conv output is consumed
    by the fused vectorized epilogue while it is still L2-resident:
    t = conv + bias + add -> t * hardswish(t), written into a preallocated NCDHW output.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_transpose.bias.contiguous()
        out = torch.empty(add.shape, device=add.device, dtype=add.dtype)  # contiguous NCDHW

        N = x_cl.size(0)
        w = self.conv_transpose.weight
        for n0 in range(0, N, CHUNK_N):
            n1 = min(N, n0 + CHUNK_N)
            conv = F.conv_transpose3d(x_cl[n0:n1], w, None,
                                      self.conv_transpose.stride,
                                      self.conv_transpose.padding,
                                      self.conv_transpose.output_padding)
            conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op when cuDNN gives NDHWC
            fused_ext.fused_chunk_epi_cuda(conv, add, bias, out, n0)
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
