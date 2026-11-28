import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

// t = (conv + bias) + add; returns t * hardswish(t) = t^2 * clamp(t+3, 0, 6) / 6
__device__ __forceinline__ float epi(float c, float a, float b) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv: channels-last-3D data, i.e. flat layout [N][S][C] (C fastest).
// add/out: NCHW, i.e. flat layout [N][C][S] (S fastest).
// Each block handles TILE_S = 64 spatial positions for one batch index n and all C channels.
// Phase 1: coalesced load of the NDHWC tile into shared memory tile[64][C+1].
// Phase 2: coalesced NCHW read of add, compute epilogue, coalesced NCHW write of out.
__global__ void tiled_epi_kernel(const float* __restrict__ conv,
                                 const float* __restrict__ add,
                                 float* __restrict__ out,
                                 const float* __restrict__ bias,
                                 int64_t S, int C) {
    extern __shared__ float tile[];   // size 64 * (C + 1)
    const int TILE_S = 64;

    const int64_t s0 = (int64_t)blockIdx.x * TILE_S;
    const int64_t n  = blockIdx.y;
    const int64_t base = n * S * (int64_t)C + s0 * (int64_t)C;
    const int64_t tile_elems = (int64_t)TILE_S * C;

    // Phase 1: coalesced read from NDHWC, scattered into padded shared memory.
    for (int64_t k = threadIdx.x; k < tile_elems; k += blockDim.x) {
        int sp = (int)(k / C);
        int c  = (int)(k % C);
        tile[sp * (C + 1) + c] = conv[base + k];
    }
    __syncthreads();

    // Phase 2: iterate outputs in NCHW order (sp fastest) for coalesced global access.
    for (int64_t j = threadIdx.x; j < tile_elems; j += blockDim.x) {
        int c  = (int)(j / TILE_S);
        int sp = (int)(j % TILE_S);
        float cv = tile[sp * (C + 1) + c];
        int64_t out_idx = n * (int64_t)C * S + (int64_t)c * S + s0 + sp;
        float av = add[out_idx];
        out[out_idx] = epi(cv, av, bias[c]);
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32,
                "float32 inputs required");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels-last 3D contiguous");
    TORCH_CHECK(bias.is_contiguous() && add.is_contiguous(), "bias and add must be contiguous");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (N, C, D, H, W)");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have numel == out_channels");
    TORCH_CHECK(S % 64 == 0, "D*H*W must be divisible by 64 for tiled epilogue");

    auto out = torch::empty(conv.sizes(), conv.options().memory_format(at::MemoryFormat::Contiguous));

    dim3 grid((unsigned)(S / 64), (unsigned)N);
    const int threads = 256;
    size_t smem = (size_t)64 * (size_t)(C + 1) * sizeof(float);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    tiled_epi_kernel<<<grid, threads, smem, stream>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        bias.data_ptr<float>(),
        S, (int)C);

    return out;
}
"""

cpp_src = ("torch::Tensor fused_add_hardswish_mul(torch::Tensor conv, torch::Tensor bias, "
           "torch::Tensor add);")

fused_ext = load_inline(
    name="fused_add_hardswish_mul_nhwc_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_add_hardswish_mul"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d (run in channels-last so cuDNN emits NDHWC output), followed by a
    single fused kernel that performs the NDHWC->NCHW permutation, bias add, residual add,
    and x * hardswish(x).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x_cl, self.conv_transpose.weight, None,
                                  stride=self.conv_transpose.stride,
                                  padding=self.conv_transpose.padding,
                                  output_padding=self.conv_transpose.output_padding)
        return fused_ext.fused_add_hardswish_mul(conv,
                                                 self.conv_transpose.bias.contiguous(),
                                                 add_input.contiguous())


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
