import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epi(float c, float a, float b) {
    float t = (c + b) + a;
    float r = fminf(fmaxf(t + 3.0f, 0.0f), 6.0f);
    return t * t * r * (1.0f / 6.0f);
}

// conv_nlc is stored NDHWC: element (n, c, s) at (n*S + s)*C + c.
// add and out are NCDHW:    element (n, c, s) at (n*C + c)*S + s.
// Each block handles a tile of 32 spatial positions x 32 channels of one sample.
__global__ void epi_nlc_to_ncdhw_kernel(const float* __restrict__ conv_nlc,
                                        const float* __restrict__ add,
                                        float* __restrict__ out,
                                        const float* __restrict__ bias,
                                        int64_t S, int C) {
    __shared__ float tile[32][33];   // [spatial][channel], padded to avoid bank conflicts

    const int64_t n  = blockIdx.z;
    const int64_t s0 = (int64_t)blockIdx.x * 32;
    const int     c0 = blockIdx.y * 32;
    const int tx = threadIdx.x;      // 0..31
    const int ty = threadIdx.y;      // 0..7

    // Coalesced load from NDHWC: consecutive threads read consecutive channels.
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {
        tile[r][tx] = conv_nlc[(n * S + s0 + r) * C + c0 + tx];
    }
    __syncthreads();

    // Coalesced store to NCDHW: consecutive threads write consecutive spatial positions.
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {
        const int c = c0 + r;
        const int64_t idx = (n * C + c) * S + s0 + tx;
        out[idx] = epi(tile[tx][r], add[idx], bias[c]);
    }
}

torch::Tensor epi_layout_fused(torch::Tensor conv_nlc, torch::Tensor bias, torch::Tensor add) {
    TORCH_CHECK(conv_nlc.is_cuda() && bias.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_nlc.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                add.scalar_type() == torch::kFloat32, "float32 inputs required");
    TORCH_CHECK(conv_nlc.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv output must be channels_last_3d");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(), "add and bias must be contiguous");
    TORCH_CHECK(add.dim() == 5 && conv_nlc.sizes() == add.sizes(), "shape mismatch");

    const int64_t N = add.size(0);
    const int64_t C = add.size(1);
    const int64_t S = add.size(2) * add.size(3) * add.size(4);
    TORCH_CHECK(S % 32 == 0 && C % 32 == 0, "D*H*W and C must be multiples of 32");
    TORCH_CHECK(bias.numel() == C, "bias must have numel == out_channels");

    auto out = torch::empty(add.sizes(), add.options());   // contiguous NCDHW
    dim3 grid((unsigned)(S / 32), (unsigned)(C / 32), (unsigned)N);
    dim3 block(32, 8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    epi_nlc_to_ncdhw_kernel<<<grid, block, 0, stream>>>(
        conv_nlc.data_ptr<float>(), add.data_ptr<float>(), out.data_ptr<float>(),
        bias.data_ptr<float>(), S, (int)C);
    return out;
}
"""

cpp_src = ("torch::Tensor epi_layout_fused(torch::Tensor conv_nlc, torch::Tensor bias, "
           "torch::Tensor add);")

fused_ext = load_inline(
    name="epi_layout_fused_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["epi_layout_fused"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    ConvTranspose3d with channels-last-3D I/O so cuDNN produces NDHWC output,
    followed by a fused custom kernel that transposes to NCDHW in shared memory
    and applies bias + add + x * hardswish(x).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                                 stride=stride, padding=padding,
                                                 output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # unused in forward, kept for parity

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(x, self.conv_transpose.weight, None,
                                  stride=self.conv_transpose.stride,
                                  padding=self.conv_transpose.padding,
                                  output_padding=self.conv_transpose.output_padding)
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return fused_ext.epi_layout_fused(conv,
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
