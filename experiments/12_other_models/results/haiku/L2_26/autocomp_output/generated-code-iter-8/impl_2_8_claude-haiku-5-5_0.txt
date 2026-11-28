import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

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

// conv : NDHWC chunk, element (n, s, c) at (n*S + s)*C + c
// add  : NCDHW chunk, element (n, c, s) at (n*C + c)*S + s
// out  : NCDHW chunk
// Grid: (S/TILE_S, N_chunk), block: THREADS.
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

    // Load phase: NDHWC tile (contiguous) -> shared memory via float4 loads
    const int vecs_in = (TILE_S * Ci) / 4;
    const int64_t base4 = ((n * S + s0) * C) / 4;
    const float4* __restrict__ conv4 = reinterpret_cast<const float4*>(conv);
    for (int v = threadIdx.x; v < vecs_in; v += THREADS) {
        float4 x = conv4[base4 + v];
        int e = v * 4;
        int ls = e / Ci;
        int c = e - ls * Ci;
        float* dst = tile + ls * CP + c;
        dst[0] = x.x; dst[1] = x.y; dst[2] = x.z; dst[3] = x.w;
    }
    __syncthreads();

    // Compute phase: each item produces 4 consecutive NCDHW outputs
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

// Applies the fused epilogue for one batch chunk, writing into a preallocated out slice.
void fused_epi_into(torch::Tensor conv, torch::Tensor add, torch::Tensor bias, torch::Tensor out) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda() && out.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5 && out.dim() == 5, "expected 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes() && out.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(add.is_contiguous() && out.is_contiguous(), "add/out must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    torch::Tensor conv_nd = conv.is_contiguous(at::MemoryFormat::ChannelsLast3d)
                                ? conv
                                : conv.contiguous(at::MemoryFormat::ChannelsLast3d);

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE_S == 0, "spatial size D*H*W must be a multiple of 32");
    TORCH_CHECK(C % 4 == 0, "channel count must be a multiple of 4");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(conv_nd.data_ptr<float>()) % 16 == 0, "conv must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(add.data_ptr<float>()) % 16 == 0, "add must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr<float>()) % 16 == 0, "out must be 16-byte aligned");

    dim3 grid((unsigned)(S / TILE_S), (unsigned)N);
    size_t smem = (size_t)TILE_S * (size_t)(C + 1) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_tiled_transpose_vec_kernel<<<grid, THREADS, smem, stream>>>(
        conv_nd.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        S, C);
}
"""

cpp_src = ("void fused_epi_into(torch::Tensor conv, torch::Tensor add, "
           "torch::Tensor bias, torch::Tensor out);")

fused_ext = load_inline(
    name="fused_epi_chunked_l2_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epi_into"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

# conv chunk = 2*64*32^3*4 B = 16.8 MB, which fits in the A100 40 MB L2
BATCH_CHUNK = 2


class ModelNew(nn.Module):
    """
    ConvTranspose3d in channels_last_3d, processed in batch chunks. Each chunk's conv
    output is consumed by the fused (conv + bias + add) -> x * hardswish(x) epilogue
    while it is still L2-resident, avoiding a DRAM round trip of the intermediate.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add = add_input.contiguous()
        bias = self.bias.reshape(-1).contiguous()
        out = torch.empty_like(add)
        N = x.size(0)
        for b0 in range(0, N, BATCH_CHUNK):
            b1 = min(N, b0 + BATCH_CHUNK)
            conv = self.conv_transpose(x[b0:b1])  # NDHWC chunk
            fused_ext.fused_epi_into(conv, add[b0:b1], bias, out[b0:b1])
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
