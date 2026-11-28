import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Chunked batch pipeline:
#   for each chunk of Nc samples:
#     conv_c = conv_transpose3d(x_nd[chunk])          (NDHWC output, ~16.8 MB, L2-resident)
#     out[chunk] = t * hardswish(t), t = conv_c + bias[c] + add[chunk]
# The epilogue is the same tiled, float4-vectorized kernel as before, now launched per chunk
# with pointers offset to the chunk, so the conv intermediate is re-read from L2 rather than DRAM.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <algorithm>

#define TILE_S 32
#define THREADS 256
#define CHUNK_N 2

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv : NDHWC layout (for one chunk), element (n, s, c) at (n*S + s)*C + c
// add  : NCDHW layout (for one chunk), element (n, c, s) at (n*C + c)*S + s
// out  : NCDHW layout (for one chunk)
// Grid: (S/TILE_S, Nc), block: THREADS.
__global__ void epi_tiled_transpose_vec_kernel(const float* __restrict__ conv,
                                               const float* __restrict__ add,
                                               const float* __restrict__ bias,
                                               float* __restrict__ out,
                                               int64_t S, int64_t C) {
    extern __shared__ float tile[];
    const int64_t n = blockIdx.y;
    const int64_t s0 = (int64_t)blockIdx.x * TILE_S;
    const int CP = (int)C + 1;
    const int Ci = (int)C;

    // ---- Load phase: conv (NDHWC tile, contiguous) -> shared memory, float4 loads ----
    const int vecs_in = (TILE_S * Ci) / 4;
    const int64_t base4 = ((n * S + s0) * C) / 4;
    const float4* __restrict__ conv4 = reinterpret_cast<const float4*>(conv);
    for (int v = threadIdx.x; v < vecs_in; v += THREADS) {
        float4 x = conv4[base4 + v];
        int e = v * 4;
        int ls = e / Ci;
        int c = e - ls * Ci;
        float* dst = tile + ls * CP + c;
        dst[0] = x.x;
        dst[1] = x.y;
        dst[2] = x.z;
        dst[3] = x.w;
    }
    __syncthreads();

    // ---- Compute phase: (channel, group of 4 spatial positions) per work item ----
    const int items = Ci * (TILE_S / 4);
    const float4* __restrict__ add4 = reinterpret_cast<const float4*>(add);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);
    for (int it = threadIdx.x; it < items; it += THREADS) {
        const int g = it & (TILE_S / 4 - 1);
        const int c = it >> 3;
        const int r = g * 4;
        const int64_t oi = (n * C + c) * S + s0 + r;
        const float b = bias[c];
        const float4 a = add4[oi >> 2];

        float4 o;
        o.x = epi_bias(tile[(r + 0) * CP + c], b, a.x);
        o.y = epi_bias(tile[(r + 1) * CP + c], b, a.y);
        o.z = epi_bias(tile[(r + 2) * CP + c], b, a.z);
        o.w = epi_bias(tile[(r + 3) * CP + c], b, a.w);
        out4[oi >> 2] = o;
    }
}

// Host driver: loops over batch chunks in C++, running conv_transpose3d on each chunk
// and immediately applying the fused epilogue while the chunk output is L2-resident.
torch::Tensor fused_chunked_forward(torch::Tensor x_nd, torch::Tensor weight,
                                    torch::Tensor add, torch::Tensor bias,
                                    int64_t stride, int64_t padding, int64_t output_padding) {
    TORCH_CHECK(x_nd.is_cuda() && weight.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x_nd.scalar_type() == torch::kFloat32 && weight.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32 && bias.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(x_nd.dim() == 5 && add.dim() == 5, "expected 5D tensors");
    TORCH_CHECK(x_nd.is_contiguous(at::MemoryFormat::ChannelsLast3d), "x must be channels-last-3d");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = add.size(0);
    const int64_t C = add.size(1);
    const int64_t S = add.size(2) * add.size(3) * add.size(4);
    TORCH_CHECK(x_nd.size(0) == N, "batch mismatch");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE_S == 0, "spatial size D*H*W must be a multiple of 32");
    TORCH_CHECK(C % 4 == 0, "channel count must be a multiple of 4 for float4 access");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(add.data_ptr<float>()) % 16 == 0,
                "add must be 16-byte aligned");

    auto out = torch::empty(add.sizes(), add.options());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr<float>()) % 16 == 0,
                "out must be 16-byte aligned");

    std::vector<int64_t> st{stride, stride, stride};
    std::vector<int64_t> pd{padding, padding, padding};
    std::vector<int64_t> op{output_padding, output_padding, output_padding};
    std::vector<int64_t> dl{1, 1, 1};

    const size_t smem = (size_t)TILE_S * (size_t)(C + 1) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    for (int64_t n0 = 0; n0 < N; n0 += CHUNK_N) {
        const int64_t nc = std::min<int64_t>(CHUNK_N, N - n0);
        at::Tensor xin = x_nd.narrow(0, n0, nc);
        at::Tensor conv_c = at::conv_transpose3d(xin, weight,
                                                 c10::optional<at::Tensor>(),
                                                 st, pd, op, 1, dl);
        if (!conv_c.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
            conv_c = conv_c.contiguous(at::MemoryFormat::ChannelsLast3d);
        }

        dim3 grid((unsigned)(S / TILE_S), (unsigned)nc);
        epi_tiled_transpose_vec_kernel<<<grid, THREADS, smem, stream>>>(
            conv_c.data_ptr<float>(),
            add.data_ptr<float>() + n0 * C * S,
            bias.data_ptr<float>(),
            out.data_ptr<float>() + n0 * C * S,
            S, C);
    }

    return out;
}
"""

cpp_src = ("torch::Tensor fused_chunked_forward(torch::Tensor x_nd, torch::Tensor weight, "
           "torch::Tensor add, torch::Tensor bias, int64_t stride, int64_t padding, "
           "int64_t output_padding);")

fused_ext = load_inline(
    name="fused_chunked_bias_add_hardswish_mul_ndhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_chunked_forward"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (weight owned by this module) executed per batch chunk in channels_last_3d,
    each chunk's conv output immediately consumed by a fused (conv + bias + add) -> x * hardswish(x)
    epilogue that writes NCDHW with 16-byte vectorized accesses. Chunking keeps the conv
    intermediate L2-resident between the dgrad and the epilogue.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)
        self.stride = int(stride)
        self.padding = int(padding)
        self.output_padding = int(output_padding)

    def forward(self, x, add_input):
        x_nd = x.contiguous(memory_format=torch.channels_last_3d)
        return fused_ext.fused_chunked_forward(
            x_nd,
            self.conv_transpose.weight.contiguous(),
            add_input.contiguous(),
            self.conv_bias.contiguous(),
            self.stride,
            self.padding,
            self.output_padding,
        )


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
