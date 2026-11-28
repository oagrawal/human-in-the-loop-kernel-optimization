import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue on the channels-last-3D conv output (per batch chunk):
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# The conv chunk (NDHWC) is read with 16-byte float4 loads through a shared-memory tile,
# and written in NCDHW with 16-byte float4 stores. The kernel is launched on the current
# stream, so a chunk launched inside torch.cuda.stream(st) runs on that side stream.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

#define TILE_S 32
#define THREADS 256

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv : NDHWC layout, element (n, s, c) at (n*S + s)*C + c   (chunk-local n)
// add  : NCDHW layout, element (n, c, s) at (n*C + c)*S + s   (chunk-local n)
// out  : NCDHW layout
// Grid: (S/TILE_S, N), block: THREADS.
// Shared tile is [TILE_S spatial][C+1] (pad avoids bank conflicts).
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
        int e = v * 4;            // element index within the tile
        int ls = e / Ci;          // spatial index within tile
        int c = e - ls * Ci;      // channel (multiple of 4, C % 4 == 0)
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
        const int g = it & (TILE_S / 4 - 1);   // group of 4 spatial positions
        const int c = it >> 3;                  // channel
        const int r = g * 4;                    // first spatial index in tile
        const int64_t oi = (n * C + c) * S + s0 + r;   // 4-element aligned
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

// Writes into a caller-provided contiguous NCDHW `out`; does not allocate.
void fused_bias_add_hardswish_mul_ndhwc_into(torch::Tensor conv, torch::Tensor add,
                                             torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5, "expected 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch (conv vs add)");
    TORCH_CHECK(out.sizes() == add.sizes(), "shape mismatch (out vs add)");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last-3d (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE_S == 0, "spatial size D*H*W must be a multiple of 32");
    TORCH_CHECK(C % 4 == 0, "channel count must be a multiple of 4 for float4 access");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(conv.data_ptr<float>()) % 16 == 0,
                "conv must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(add.data_ptr<float>()) % 16 == 0,
                "add must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr<float>()) % 16 == 0,
                "out must be 16-byte aligned");

    dim3 grid((unsigned)(S / TILE_S), (unsigned)N);
    size_t smem = (size_t)TILE_S * (size_t)(C + 1) * sizeof(float);
    // Launches on the current stream: inside torch.cuda.stream(st) this is st.
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_tiled_transpose_vec_kernel<<<grid, THREADS, smem, stream>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        S, C);
}
"""

cpp_src = ("void fused_bias_add_hardswish_mul_ndhwc_into("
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
    ConvTranspose3d in channels_last_3d (NDHWC) followed by a fused
    (conv + bias + add) -> x * hardswish(x) epilogue writing NCDHW.
    The batch is split into chunks; each chunk's dgrad conv and epilogue run on a
    side stream so the DRAM-bound epilogue of one chunk overlaps the dgrad of the next.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape,
                 num_chunks=8, num_streams=2):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias.
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

        self.num_chunks = num_chunks
        self.num_streams = num_streams
        self._streams = None  # created lazily on first forward (device-safe)

    def _get_streams(self):
        if self._streams is None:
            self._streams = [torch.cuda.Stream() for _ in range(self.num_streams)]
        return self._streams

    def forward(self, x, add_input):
        main = torch.cuda.current_stream(x.device)

        # Layout conversion once on the main stream.
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_bias.contiguous()
        out = torch.empty_like(add)

        # Make side streams wait for the layout conversion.
        ready = torch.cuda.Event()
        ready.record(main)

        streams = self._get_streams()
        N = x.size(0)
        nchunks = max(1, min(self.num_chunks, N))
        cs = (N + nchunks - 1) // nchunks

        used = []
        for i in range(nchunks):
            s = i * cs
            e = min(N, s + cs)
            if s >= e:
                break
            st = streams[i % len(streams)]
            if st not in used:
                used.append(st)
            st.wait_event(ready)
            with torch.cuda.stream(st):
                conv = self.conv_transpose(x[s:e])  # NDHWC chunk, dgrad on side stream
                fused_ext.fused_bias_add_hardswish_mul_ndhwc_into(
                    conv, add[s:e], bias, out[s:e])

        # Main stream waits for all chunks before out is consumed.
        for st in used:
            main.wait_stream(st)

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
