import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Epilogue on channels_last_3d (NDHWC) conv output:
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# The batch is processed in chunks so that each chunk's conv output is still
# L2-resident when the epilogue reads it. The kernel itself is unchanged: narrowed
# tensors carry their storage offset, and blockIdx.y indexes samples within a chunk.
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

// conv, out : NDHWC  -> element (n, s, c) at ((n*S + s) * C + c)
// add       : NCDHW  -> element (n, c, s) at ((n*C + c) * S + s)
// grid = (S / TILE_S, N), block = THREADS
__global__ void __launch_bounds__(THREADS)
epi_ndhwc_tile_kernel(const float* __restrict__ conv,
                      const float* __restrict__ add,
                      const float* __restrict__ bias,
                      float* __restrict__ out,
                      int64_t S) {
    __shared__ float tile[TILE_C][TILE_S + 1];  // padded by one column to avoid bank conflicts
    __shared__ float sb[TILE_C];

    const int n = blockIdx.y;
    const int s0 = blockIdx.x * TILE_S;
    const int tid = threadIdx.x;

    if (tid < TILE_C) sb[tid] = bias[tid];

    // Stage add tile: coalesced reads along s (contiguous in NCDHW).
    const float* add_n = add + (int64_t)n * TILE_C * S + s0;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int idx = tid + k * THREADS;
        int c = idx / TILE_S;
        int s = idx % TILE_S;
        tile[c][s] = add_n[(int64_t)c * S + s];
    }
    __syncthreads();

    // The conv/out tile for (n, s0..s0+31, all c) is one contiguous 2048-float chunk in NDHWC.
    const int64_t base = ((int64_t)n * S + s0) * TILE_C;
    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        int idx = tid + k * THREADS;
        int sl = idx / TILE_C;
        int c = idx % TILE_C;
        float t = (conv[base + idx] + sb[c]) + tile[c][sl];
        float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
        out[base + idx] = t * t * r * (1.0f / 6.0f);
    }
}

// Writes into a preallocated NDHWC output (chunk-local views are accepted).
torch::Tensor fused_bias_add_hardswish_mul_cl(torch::Tensor conv, torch::Tensor add,
                                              torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5, "expected 5D tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch (conv vs add)");
    TORCH_CHECK(conv.sizes() == out.sizes(), "shape mismatch (conv vs out)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(out.is_contiguous(at::MemoryFormat::ChannelsLast3d), "out must be NDHWC");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(C == 64, "kernel is specialized for C == 64");
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % 32 == 0, "spatial size D*H*W must be a multiple of 32");

    // Conv output in channels_last_3d (no-op if cuDNN already produced NDHWC).
    auto conv_cl = conv.contiguous(at::MemoryFormat::ChannelsLast3d);
    TORCH_CHECK(conv_cl.is_contiguous(at::MemoryFormat::ChannelsLast3d), "conv must be NDHWC");

    if (N > 0 && S > 0) {
        dim3 grid((unsigned)(S / 32), (unsigned)N);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        epi_ndhwc_tile_kernel<<<grid, 256, 0, stream>>>(
            conv_cl.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            S);
    }
    return out;
}
"""

cpp_src = ("torch::Tensor fused_bias_add_hardswish_mul_cl("
           "torch::Tensor conv, torch::Tensor add, torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_chunk_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_mul_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

# Number of samples per chunk. Keeps each conv-output chunk (~16.8 MB) L2-resident
# between cuDNN's write and the epilogue's read.
CHUNK = 2


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed in channels_last_3d (NDHWC) over batch chunks. For each
    chunk, cuDNN writes the conv output and the fused (conv + bias + add) ->
    x * hardswish(x) kernel consumes it while it is still hot in L2. All chunks write
    into one preallocated NDHWC output tensor.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias (fan_in from weight.size(1) * k^3).
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        add_c = add_input.contiguous()
        bias = self.conv_bias.contiguous()

        N = x_cl.size(0)
        out = torch.empty(add_c.shape, dtype=torch.float32, device=x_cl.device,
                          memory_format=torch.channels_last_3d)

        for i0 in range(0, N, CHUNK):
            nb = min(CHUNK, N - i0)
            conv = self.conv_transpose(x_cl.narrow(0, i0, nb))
            fused_ext.fused_bias_add_hardswish_mul_cl(
                conv,
                add_c.narrow(0, i0, nb),
                bias,
                out.narrow(0, i0, nb),
            )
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
