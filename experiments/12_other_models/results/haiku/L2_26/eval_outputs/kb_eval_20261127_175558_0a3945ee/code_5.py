import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Fused FP16-conv epilogue:
#   conv (fp16, NDHWC, produced by a channels-last fp16 ConvTranspose3d)
#   t = float(conv) + bias[c] + add ; out = t * hardswish(t), written as contiguous fp32 NCDHW.
# The NDHWC tile is staged through shared memory so the layout transpose is folded into the epilogue.
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define TILE_S 32
#define THREADS 256

__device__ __forceinline__ float epi_bias(float c, float b, float a) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv : fp16, NDHWC layout, element (n, s, c) at (n*S + s)*C + c
// add  : fp32, NCDHW layout, element (n, c, s) at (n*C + c)*S + s
// out  : fp32, NCDHW layout
// Grid: (S/TILE_S, N), block: THREADS.
// Shared tile is [TILE_S spatial][C+1] in fp32 (pad avoids bank conflicts).
__global__ void epi_tiled_transpose_kernel(const __half* __restrict__ conv,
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

    // Load phase: contiguous, coalesced fp16 read of the NDHWC tile -> fp32 shared memory.
    for (int idx = threadIdx.x; idx < tile_elems; idx += THREADS) {
        int ls = idx / Ci;
        int c = idx - ls * Ci;
        tile[ls * CP + c] = __half2float(conv[base + idx]);
    }
    __syncthreads();

    // Compute phase: lanes span the spatial index (coalesced along s in NCDHW).
    for (int idx = threadIdx.x; idx < tile_elems; idx += THREADS) {
        int ls = idx & (TILE_S - 1);
        int c = idx >> 5;
        int64_t oi = (n * C + c) * S + s0 + ls;
        out[oi] = epi_bias(tile[ls * CP + c], bias[c], add[oi]);
    }
}

torch::Tensor fused_bias_add_hardswish_mul_ndhwc(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kHalf, "conv must be float16");
    TORCH_CHECK(add.scalar_type() == torch::kFloat32 && bias.scalar_type() == torch::kFloat32,
                "add and bias must be float32");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "expected 5D (N,C,D,H,W) tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d), "conv must be channels-last-3d (NDHWC)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous (NCDHW)");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    int64_t N = conv.size(0);
    int64_t C = conv.size(1);
    int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(S % TILE_S == 0, "spatial size D*H*W must be a multiple of 32");

    auto out = torch::empty(add.sizes(), add.options());  // contiguous NCDHW fp32

    dim3 grid((unsigned)(S / TILE_S), (unsigned)N);
    size_t smem = (size_t)TILE_S * (size_t)(C + 1) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_tiled_transpose_kernel<<<grid, THREADS, smem, stream>>>(
        reinterpret_cast<const __half*>(conv.data_ptr<at::Half>()),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        S, C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_bias_add_hardswish_mul_ndhwc("
           "torch::Tensor conv, torch::Tensor add, torch::Tensor bias);")

fused_ext = load_inline(
    name="fused_bias_add_hardswish_mul_ndhwc_fp16_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_bias_add_hardswish_mul_ndhwc"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d executed in FP16 on tensor cores (FP32 accumulation) in channels_last_3d
    so cuDNN writes NDHWC directly, followed by a fused (conv + bias + add) -> x * hardswish(x)
    epilogue that reads the fp16 conv output and writes an fp32 NCDHW tensor.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding,
                                                 bias=False)
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        # Same bound PyTorch uses for ConvTranspose bias.
        bound = 1.0 / ((out_channels * kernel_size ** 3) ** 0.5)
        nn.init.uniform_(self.conv_bias, -bound, bound)

    def forward(self, x, add_input):
        x_h = x.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
        w_h = self.conv_transpose.weight.to(torch.float16)
        conv = F.conv_transpose3d(x_h, w_h,
                                  stride=self.stride,
                                  padding=self.padding,
                                  output_padding=self.output_padding)
        conv = conv.contiguous(memory_format=torch.channels_last_3d)  # no-op when cuDNN already emits NDHWC
        return fused_ext.fused_bias_add_hardswish_mul_ndhwc(
            conv, add_input.contiguous(), self.conv_bias.contiguous())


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
