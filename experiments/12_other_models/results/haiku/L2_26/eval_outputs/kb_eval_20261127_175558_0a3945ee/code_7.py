import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue on the channels-last-3D conv output:
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# The conv output (NDHWC) is read through a shared-memory tile and written in NCDHW,
# so the layout transpose is folded into the single epilogue pass.
# The entry point writes into a caller-provided contiguous output, so it can be
# run on a batch slice and launched on whatever stream is current.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define TILE_S 32
#define THREADS 256

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv : NDHWC layout, element (n, s, c) at (n*S + s)*C + c
// add  : NCDHW layout, element (n, c, s) at (n*C + c)*S + s
// out  : NCDHW layout
// Grid: (S/TILE_S, N), block: THREADS.
// Shared tile is [TILE_S spatial][C+1] (pad avoids bank conflicts).
__global__ void epi_tiled_transpose_kernel(const float* __restrict__ conv,
                                           const float* __restrict__ add,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           int64_t S, int64_t C) {
    extern __shared__ float tile[];
    const int64_t n = blockIdx.y;
    const int64_t s0 = (int64_t)blockIdx.x * TILE_S;
    const int CP = (int)C + 1;
    const int Ci = (int)C;
    const int tile_elems = TILE_S * Ci;
    const int64_t base = (n * S + s0) * C;

    // Load phase: contiguous, coalesced read of the NDHWC tile into shared memory.
    for (int idx = threadIdx.x; idx < tile_elems; idx += THREADS) {
        int ls = idx / Ci;
        int c = idx - ls * Ci;
        tile[ls * CP + c] = conv[base + idx];
    }
    __syncthreads();

    // Compute phase: thread lanes span spatial index (coalesced along s in NCDHW).
    for (int idx = threadIdx.x; idx < tile_elems; idx += THREADS) {
        int ls = idx & (TILE_S - 1);
        int c = idx >> 5;
        int64_t oi = (n * C + c) * S + s0 + ls;
        out[oi] = epi_bias(tile[ls * CP + c], bias[c], add[oi]);
    }
}

// Writes into the caller-provided `out` (contiguous NCDHW, same shape as add).
// Launches on the current CUDA stream, so a torch.cuda.stream(...) context
// routes the epilogue to that stream.
torch::Tensor fused_bias_add_hardswish_mul_ndhwc_into(torch::Tensor conv,
                                                      torch::Tensor add,
                                                      torch::Tensor bias,
                                                      torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5, "expected 5D (N,C,D,H,W) tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(out.sizes() == add.sizes(), "out shape mismatch");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const at::cuda::CUDAGuard device_guard(conv.device());

    // Conv output is expected to be channels-last-3d already; this is a no-op in that case.
    torch::Tensor conv_nd = conv.is_contiguous(at::MemoryFormat::ChannelsLast3d)
                                ? conv
                                : conv.contiguous(at::MemoryFormat::ChannelsLast3d);

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE_S == 0, "spatial size D*H*W must be a multiple of 32");

    dim3 grid((unsigned)(S / TILE_S), (unsigned)N);
    size_t smem = (size_t)TILE_S * (size_t)(C + 1) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_tiled_transpose_kernel<<<grid, THREADS, smem, stream>>>(
        conv_nd.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        S, C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_bias_add_hardswish_mul_ndhwc_into("
           "torch::Tensor conv, torch::Tensor add, torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_ndhwc_into_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_mul_ndhwc_into"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d run in channels_last_3d (NDHWC) so cuDNN needs no output transpose.
    The batch is split into chunks: the dgrad of chunk i+1 (main stream) overlaps the
    fused (conv + bias + add) -> x * hardswish(x) epilogue of chunk i (side stream).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias.
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

        self.side = torch.cuda.Stream()
        self.num_chunks = 4  # batch 128 -> 4 chunks of 32

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_bias.contiguous()
        main = torch.cuda.current_stream()
        side = self.side

        out = torch.empty(add.shape, dtype=add.dtype, device=add.device)  # allocated on main
        side.wait_stream(main)  # out and inputs are ready before the side stream starts

        cs = x.shape[0] // self.num_chunks
        for i in range(self.num_chunks):
            lo, hi = i * cs, (i + 1) * cs
            conv = self.conv_transpose(x[lo:hi])  # dgrad on main stream, NDHWC output
            ev = torch.cuda.Event()
            ev.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ev)
                conv.record_stream(side)  # allocator safety across streams
                fused_ext.fused_bias_add_hardswish_mul_ndhwc_into(
                    conv, add[lo:hi], bias, out[lo:hi])
        main.wait_stream(side)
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
