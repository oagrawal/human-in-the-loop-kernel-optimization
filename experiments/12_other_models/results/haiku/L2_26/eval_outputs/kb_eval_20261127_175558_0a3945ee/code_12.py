import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused epilogue with folded layout conversion:
#   conv : NDHWC (channels_last_3d) physical layout, read coalesced over channels
#   add  : NCDHW, read coalesced over spatial
#   out  : NCDHW, written coalesced over spatial (preallocated, written into a batch slice)
#   t = conv + bias[c] + add ; out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
# A 32(channel) x 32(spatial) shared-memory tile transposes the conv tile.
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

// grid = (S/32, C/32, N), block = (32, 8)
__global__ void __launch_bounds__(256)
epi_transpose_kernel(const float* __restrict__ conv,   // NDHWC: [n][s][c]
                     const float* __restrict__ add,    // NCDHW: [n][c][s]
                     const float* __restrict__ bias,   // [C]
                     float* __restrict__ out,          // NCDHW: [n][c][s]
                     int64_t S, int64_t C) {
    __shared__ float tile[TILE][TILE + 1];

    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7
    const int64_t n  = blockIdx.z;
    const int64_t c0 = (int64_t)blockIdx.y * TILE;
    const int64_t s0 = (int64_t)blockIdx.x * TILE;

    // Load phase: channel is the fast dimension of the NDHWC conv tensor -> coalesced.
    const float* cbase = conv + n * S * C;
    #pragma unroll
    for (int k = 0; k < TILE / 8; ++k) {
        int s_l = ty + 8 * k;
        tile[s_l][tx] = cbase[(s0 + s_l) * C + c0 + tx];
    }
    __syncthreads();

    // Store phase: spatial is the fast dimension of NCDHW -> coalesced for add read and out write.
    const float* abase = add + n * C * S;
    float* obase = out + n * C * S;
    #pragma unroll
    for (int k = 0; k < TILE / 8; ++k) {
        int c_l = ty + 8 * k;
        int64_t c = c0 + c_l;
        int64_t idx = c * S + s0 + tx;
        float cv = tile[tx][c_l];           // transposed read, conflict-free with padding
        obase[idx] = epi_act(cv, bias[c], abase[idx]);
    }
}

// Writes into a preallocated contiguous NCDHW output (may be a batch slice view).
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
    dim3 block(TILE, 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_transpose_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(), add.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), S, C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_epilogue_cl(torch::Tensor conv, torch::Tensor add, "
           "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_epilogue_cl_ext_streams",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epilogue_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

NUM_CHUNKS = 4


class ModelNew(nn.Module):
    """
    ConvTranspose3d (no bias) followed by a fused (conv + bias + add) -> x * hardswish(x)
    epilogue that also performs the NDHWC -> NCDHW layout conversion in shared memory.
    The batch is split into NUM_CHUNKS slices; each slice's conv + epilogue runs on its own
    side stream so the low-occupancy dgrad-style conv overlaps the DRAM-bound epilogue.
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
        self.streams = [torch.cuda.Stream() for _ in range(NUM_CHUNKS)]

    def forward(self, x, add_input):
        main = torch.cuda.current_stream()
        N = x.shape[0]

        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.conv_bias.contiguous()
        out = torch.empty_like(add)  # contiguous NCDHW

        ready = torch.cuda.Event()
        ready.record(main)

        done = []
        for i, s in enumerate(self.streams):
            n0 = i * N // NUM_CHUNKS
            n1 = (i + 1) * N // NUM_CHUNKS
            with torch.cuda.stream(s):
                s.wait_event(ready)
                y = self.conv_transpose(x[n0:n1])
                y = y.contiguous(memory_format=torch.channels_last_3d)
                fused_ext.fused_epilogue_cl(y, add[n0:n1], bias, out[n0:n1])
                ev = torch.cuda.Event()
                ev.record(s)
                done.append(ev)

        for ev in done:
            main.wait_event(ev)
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
