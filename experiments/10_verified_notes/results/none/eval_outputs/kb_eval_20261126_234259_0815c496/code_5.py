import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postconv_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_postconv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cfloat>

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t spatial_size,
    int channels) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int POSITIONS_PER_WARP = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Each warp processes several spatial positions sequentially.
    for (int item = 0; item < POSITIONS_PER_WARP; ++item) {
        const int64_t q =
            static_cast<int64_t>(blockIdx.x) *
                (WARPS_PER_BLOCK * POSITIONS_PER_WARP) +
            static_cast<int64_t>(item) * WARPS_PER_BLOCK + warp_id;

        // q is identical across all lanes in a warp, so this branch is uniform.
        if (q < total_positions) {
            const int64_t batch = q / spatial_size;
            const int64_t spatial = q - batch * spatial_size;
            const int64_t base = (batch * spatial_size + spatial) * channels;

            float value_min = FLT_MAX;
            for (int c = lane; c < channels; c += 32) {
                value_min = fminf(value_min, conv[base + c] + bias[c]);
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                value_min = fminf(
                    value_min,
                    __shfl_down_sync(0xffffffff, value_min, offset));
            }

            if (lane == 0) {
                out[q] = tanhf(tanhf(value_min));
            }
        }
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 256;
    constexpr int positions_per_block = 8 * 32;
    const int blocks = static_cast<int>(
        (total_positions + positions_per_block - 1) / positions_per_block);

    fused_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        spatial_size,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postconv = load_inline(
    name="fused_postconv_min_tanh_nhwc",
    cpp_sources=_fused_postconv_cpp,
    cuda_sources=_fused_postconv_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        # Keep the OIHW-shaped weight tensor in channels-last memory format.
        with torch.no_grad():
            self.conv.weight.data = self.conv.weight.data.contiguous(
                memory_format=torch.channels_last
            )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_postconv.fused_min_tanh_cuda(conv, self.conv.bias)


def get_inputs():
    batch_size = 128
    in_channels = 16
    height = width = 256
    return [torch.rand(batch_size, in_channels, height, width, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
