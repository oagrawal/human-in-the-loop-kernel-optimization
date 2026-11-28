import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Epilogue kernel: reads conv in NDHWC (channels_last_3d) layout produced by cuDNN,
# transposes through shared memory, and writes NCDHW output.
# Computes t = conv + bias[c] + add ;  out = t * hardswish(t) = t^2 * clamp(t+3,0,6) / 6
cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epi_val(float t) {
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// Block: 32 x 8 threads (256). Tile: 32 spatial positions x 32 channels for one sample n.
// Grid: (DHW/32, C/32, N).
__global__ void epi_transpose_kernel(const float* __restrict__ conv_ndhwc,
                                     const float* __restrict__ bias,
                                     const float* __restrict__ add,
                                     float* __restrict__ out,
                                     int64_t C,
                                     int64_t DHW) {
    __shared__ float tile[32][33];  // +1 padding avoids bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int64_t c0 = (int64_t)blockIdx.y * 32;
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    // Load phase: NDHWC read; consecutive tx -> consecutive channels (coalesced).
    const float* in_n = conv_ndhwc + n * DHW * C;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int sl = ty + 8 * i;
        tile[sl][tx] = in_n[(s0 + sl) * C + c0 + tx];
    }
    __syncthreads();

    // Store phase: NCDHW write; consecutive tx -> consecutive spatial positions (coalesced).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int cl = ty + 8 * i;
        int64_t c = c0 + cl;
        int64_t idx = (n * C + c) * DHW + s0 + tx;
        float t = tile[tx][cl] + __ldg(bias + c) + add[idx];
        out[idx] = epi_val(t);
    }
}

torch::Tensor fused_epi_cl(torch::Tensor conv, torch::Tensor add, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv.dim() == 5, "conv must be 5D (NCDHW logical shape)");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d (NDHWC physical layout)");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "shape mismatch");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t DHW = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == C, "bias must have C elements");
    TORCH_CHECK(DHW % 32 == 0 && C % 32 == 0, "DHW and C must be divisible by 32");

    auto out = torch::empty_like(add);  // NCDHW contiguous

    dim3 grid((unsigned)(DHW / 32), (unsigned)(C / 32), (unsigned)N);
    dim3 block(32, 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    epi_transpose_kernel<<<grid, block, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        C, DHW);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

cpp_src = "torch::Tensor fused_epi_cl(torch::Tensor conv, torch::Tensor add, torch::Tensor bias);"

fused_ext = load_inline(
    name="fused_epi_cl_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["fused_epi_cl"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d fed with a channels_last_3d input so cuDNN emits NDHWC output.
    The bias add, residual add, and hardswish-multiply epilogue is fused with a
    shared-memory tiled transpose that writes the NCDHW result directly, removing
    the separate layout-conversion pass.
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
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding)
        return fused_ext.fused_epi_cl(conv,
                                      add_input.contiguous(),
                                      self.conv_transpose.bias.contiguous())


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
