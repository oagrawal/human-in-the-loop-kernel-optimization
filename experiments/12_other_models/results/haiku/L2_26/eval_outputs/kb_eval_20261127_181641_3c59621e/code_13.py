import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue with folded layout conversion (float4-vectorized), chunk-aware:
#   conv : NDHWC (channels_last_3d) physical layout, read as float4 over channels
#   add  : NCDHW, read as float4 over spatial
#   out  : NCDHW, written as float4 over spatial (caller-provided, may be a batch slice)
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# A 32(channel) x 32(spatial) shared-memory tile transposes the conv tile.
# Block = 256 threads (1-D). The batch count is taken from gridDim.z, so any batch chunk works.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#define TILE 32

__device__ __forceinline__ float epi_act(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// grid = (S/32, C/32, N), block = 256 threads (1-D)
__global__ void __launch_bounds__(256)
epi_transpose_v4_kernel(const float* __restrict__ conv,   // NDHWC: [n][s][c]
                        const float* __restrict__ add,    // NCDHW: [n][c][s]
                        const float* __restrict__ bias,   // [C]
                        float* __restrict__ out,          // NCDHW: [n][c][s]
                        int64_t S, int64_t C) {
    __shared__ float tile[TILE][TILE + 1];

    const int tid = threadIdx.x;      // 0..255
    const int tx4 = tid & 7;          // float4 index along channels (load phase)
    const int sr  = tid >> 3;         // spatial row 0..31 (load phase)
    const int sx  = tid & 7;          // float4 index along spatial (store phase)
    const int cl  = tid >> 3;         // channel row 0..31 (store phase)

    const int64_t n  = blockIdx.z;
    const int64_t c0 = (int64_t)blockIdx.y * TILE;
    const int64_t s0 = (int64_t)blockIdx.x * TILE;
    const int64_t c  = c0 + cl;

    const float* cbase = conv + n * S * C;
    const float* abase = add + n * C * S;
    float* obase = out + n * C * S;

    // Load phase: 16-byte coalesced read of the NDHWC conv tile.
    float4 v = reinterpret_cast<const float4*>(cbase + (s0 + sr) * C + c0)[tx4];

    // Prefetch add operand and bias before the barrier (independent of conv tile).
    float4 a = reinterpret_cast<const float4*>(abase + c * S + s0)[sx];
    float b = bias[c];

    tile[sr][4 * tx4 + 0] = v.x;
    tile[sr][4 * tx4 + 1] = v.y;
    tile[sr][4 * tx4 + 2] = v.z;
    tile[sr][4 * tx4 + 3] = v.w;
    __syncthreads();

    // Store phase: transposed read from shared memory, conflict-free with padding.
    float4 cv;
    cv.x = tile[4 * sx + 0][cl];
    cv.y = tile[4 * sx + 1][cl];
    cv.z = tile[4 * sx + 2][cl];
    cv.w = tile[4 * sx + 3][cl];

    float4 o;
    o.x = epi_act(cv.x, b, a.x);
    o.y = epi_act(cv.y, b, a.y);
    o.z = epi_act(cv.z, b, a.z);
    o.w = epi_act(cv.w, b, a.w);

    reinterpret_cast<float4*>(obase + c * S + s0)[sx] = o;
}

// Writes into a caller-provided contiguous NCDHW output (可 a batch slice of the full output).
torch::Tensor fused_epilogue_cl(torch::Tensor conv, torch::Tensor add,
                                torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5, "expected 5D NCDHW-shaped tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(out.sizes() == add.sizes(), "out shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv output must be channels_last_3d contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE == 0, "S = D*H*W must be a multiple of 32");
    TORCH_CHECK(C % TILE == 0, "C must be a multiple of 32");

    dim3 grid((unsigned)(S / TILE), (unsigned)(C / TILE), (unsigned)N);
    dim3 block(256);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_transpose_v4_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(), add.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), S, C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_epilogue_cl(torch::Tensor conv, torch::Tensor add, "
           "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_epilogue_cl_chunked_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epilogue_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

# Batch chunk size for the conv / epilogue pipeline (conv chunk ~33.5 MB, fits in A100 L2).
CHUNK_N = 4


class ModelNew(nn.Module):
    """
    ConvTranspose3d (no bias) with channels-last output, pipelined over batch chunks.
    The conv for chunk k+1 runs on the current stream while the fused
    (conv + bias + add) -> x * hardswish(x) epilogue, including the NDHWC -> NCDHW
    layout conversion, runs for chunk k on a side stream. Each conv chunk output is
    small enough that the epilogue can read it from L2.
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
        self.epi_stream = torch.cuda.Stream()

    def forward(self, x, add_input):
        conv_stream = torch.cuda.current_stream()
        epi_stream = self.epi_stream

        # Side stream must observe the caller's inputs before it starts.
        epi_stream.wait_stream(conv_stream)

        # Layout conversion once on the full input; slicing dim 0 keeps channels_last_3d strides.
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_bias.contiguous()

        N = x.shape[0]
        out = torch.empty(add.shape, dtype=add.dtype, device=add.device)  # contiguous NCDHW
        out.record_stream(epi_stream)

        for n0 in range(0, N, CHUNK_N):
            n1 = min(n0 + CHUNK_N, N)

            # Conv stage on the current (conv) stream.
            y = self.conv_transpose(x[n0:n1])
            y = y.contiguous(memory_format=torch.channels_last_3d)

            ev = torch.cuda.Event()
            ev.record(conv_stream)

            # Epilogue stage on the side stream, overlapping the next conv chunk.
            with torch.cuda.stream(epi_stream):
                epi_stream.wait_event(ev)
                fused_ext.fused_epilogue_cl(y, add[n0:n1], bias, out[n0:n1])
            y.record_stream(epi_stream)

        # Caller's stream must see the completed output.
        conv_stream.wait_stream(epi_stream)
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
