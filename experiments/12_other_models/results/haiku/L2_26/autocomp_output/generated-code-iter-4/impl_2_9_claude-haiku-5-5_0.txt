import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace {
constexpr int TILE_S = 32;
constexpr int TILE_C = 64;
constexpr int THREADS = 256;
constexpr int ITERS = TILE_S * TILE_C / THREADS;  // 8
}

// conv : NDHWC chunk, written by cuDNN just before -> left in L2 (default caching)
// add  : NCDHW chunk, read once                    -> __ldcs (evict-first)
// out  : NDHWC chunk, written once                 -> __stcs (evict-first)
// grid = (S / TILE_S, chunk_N), block = THREADS
__global__ void __launch_bounds__(THREADS)
epi_chunk_kernel(const float* __restrict__ conv,
                 const float* __restrict__ add,
                 const float* __restrict__ bias,
                 float* __restrict__ out,
                 int64_t S) {
    __shared__ float tile[TILE_C][TILE_S + 1];
    __shared__ float sb[TILE_C];

    const int n = blockIdx.y;
    const int s0 = blockIdx.x * TILE_S;
    const int tid = threadIdx.x;

    if (tid < TILE_C) sb[tid] = bias[tid];

    const float* add_n = add + (int64_t)n * TILE_C * S + s0;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int idx = tid + k * THREADS;
        int c = idx / TILE_S;
        int s = idx % TILE_S;
        tile[c][s] = __ldcs(add_n + (int64_t)c * S + s);
    }
    __syncthreads();

    const int64_t base = ((int64_t)n * S + s0) * TILE_C;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int idx = tid + k * THREADS;
        int sl = idx / TILE_C;
        int c = idx % TILE_C;
        float t = (conv[base + idx] + sb[c]) + tile[c][sl];
        float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
        __stcs(out + base + idx, t * t * r * (1.0f / 6.0f));
    }
}

void epi_chunk(torch::Tensor conv, torch::Tensor add, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5, "expected 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes() && conv.sizes() == out.sizes(), "shape mismatch");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(out.is_contiguous(at::MemoryFormat::ChannelsLast3d), "out must be NDHWC");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(C == 64, "kernel is specialized for C == 64");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % 32 == 0, "spatial size must be a multiple of 32");

    auto conv_cl = conv.contiguous(at::MemoryFormat::ChannelsLast3d);
    if (N == 0) return;

    dim3 grid((unsigned)(S / 32), (unsigned)N);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    epi_chunk_kernel<<<grid, THREADS, 0, stream>>>(
        conv_cl.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        S);
}
"""

cpp_src = ("void epi_chunk(torch::Tensor conv, torch::Tensor add, "
           "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="epi_chunk_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["epi_chunk"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

CHUNK = 2  # 2 samples x 8.4 MB conv slice = 16.8 MB, resident in the 40 MB L2


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_bias.contiguous()
        out = torch.empty(add.shape, device=add.device, dtype=add.dtype,
                          memory_format=torch.channels_last_3d)
        N = x.size(0)
        for n0 in range(0, N, CHUNK):
            n1 = min(n0 + CHUNK, N)
            conv = self.conv_transpose(x[n0:n1])          # NDHWC slice from cuDNN
            fused_ext.epi_chunk(conv, add[n0:n1], bias, out[n0:n1])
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
    return [torch.rand(batch_size, in_channels, D, H, W),
            torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
