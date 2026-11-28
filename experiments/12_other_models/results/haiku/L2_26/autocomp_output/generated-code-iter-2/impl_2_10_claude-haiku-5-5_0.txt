import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused kernel with layout-aware tiling:
#   conv output is NDHWC-strided (channels_last_3d), so permute(0,2,3,4,1) is a
#   contiguous (N, S, C) view. Each block handles TS=32 consecutive spatial positions
#   across all C channels, which is one contiguous chunk of 32*C floats. The chunk is
#   staged in shared memory (padded to avoid bank conflicts), then written out in NCHW
#   order so that the `add` reads and `out` writes are coalesced along the spatial axis.
#   Computes out = y * hardswish(y), where y = conv + add.
fused_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#define TS 32

__global__ void fused_nhwc_add_hardswish_mul_kernel(const float* __restrict__ cl,   // (N, S, C) contiguous
                                                    const float* __restrict__ add,  // (N, C, S) contiguous
                                                    float* __restrict__ out,        // (N, C, S) contiguous
                                                    int C, int S) {
    extern __shared__ float tile[];   // TS * (C+1) floats

    const int s0 = blockIdx.x * TS;
    const int n  = blockIdx.y;
    const int chunk = TS * C;

    // Phase 1: coalesced load of the contiguous NDHWC chunk into shared memory.
    const float* src = cl + ((int64_t)n * S + s0) * C;
    for (int j = threadIdx.x; j < chunk; j += blockDim.x) {
        int s = j / C;
        int c = j - s * C;
        tile[s * (C + 1) + c] = src[j];
    }
    __syncthreads();

    // Phase 2: iterate with s fastest so add/out accesses are coalesced along spatial.
    for (int idx = threadIdx.x; idx < chunk; idx += blockDim.x) {
        int s = idx & (TS - 1);
        int c = idx >> 5;
        int64_t g = ((int64_t)n * C + c) * S + s0 + s;
        float conv_v = tile[s * (C + 1) + c];
        float y = conv_v + add[g];
        float t = fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        out[g] = y * (y * t * (1.0f / 6.0f));
    }
}

torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor add) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda(), "fused_forward: inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32 && add.scalar_type() == torch::kFloat32,
                "fused_forward: inputs must be float32");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5, "fused_forward: expected 5D inputs");
    TORCH_CHECK(conv.sizes() == add.sizes(), "fused_forward: shape mismatch");

    const int64_t N = conv.size(0);
    const int64_t C = conv.size(1);
    const int64_t S = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(S % TS == 0, "fused_forward: S must be divisible by 32");

    // Copy-free view when conv is channels-last_3d (NDHWC strides).
    auto cl = conv.permute({0, 2, 3, 4, 1}).contiguous();
    auto a  = add.contiguous();
    auto out = torch::empty(conv.sizes(), conv.options());  // NCHW-contiguous output

    if (N == 0 || C == 0 || S == 0) {
        return out;
    }

    c10::cuda::CUDAGuard guard(conv.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid((unsigned int)(S / TS), (unsigned int)N);
    dim3 block(256);
    size_t smem = (size_t)TS * (size_t)(C + 1) * sizeof(float);

    fused_nhwc_add_hardswish_mul_kernel<<<grid, block, smem, stream>>>(
        cl.data_ptr<float>(), a.data_ptr<float>(), out.data_ptr<float>(),
        (int)C, (int)S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

fused_cpp_src = "torch::Tensor fused_forward(torch::Tensor conv, torch::Tensor add);"

fused_ops = load_inline(
    name="fused_nhwc_add_hardswish_mul",
    cpp_sources=fused_cpp_src,
    cuda_sources=fused_cuda_src,
    functions=["fused_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    3D transposed convolution run in channels-last-3D so cuDNN returns NDHWC output
    directly. The custom kernel then folds the NDHWC->NCHW layout conversion into the
    fused add + HardSwish + multiply pass, so no standalone transpose kernel is needed.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.conv_transpose = self.conv_transpose.to(memory_format=torch.channels_last_3d)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        x = self.conv_transpose(x)
        return fused_ops.fused_forward(x, add_input)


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
    return [
        torch.rand(batch_size, in_channels, D, H, W),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride),
    ]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
