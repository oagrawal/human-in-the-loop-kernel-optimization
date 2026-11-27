import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postprocess_cpp = r"""
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t spatial,
    int channels,
    int64_t groups_per_batch,
    bool vectorizable) {
    const int64_t batch = blockIdx.y;
    const int64_t group =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= groups_per_batch) {
        return;
    }

    const int64_t pos = group * 4;
    const int64_t raw_batch_base = batch * channels * spatial;
    const int64_t out_batch_base = batch * spatial;

    if (vectorizable) {
        float4 minimum = *reinterpret_cast<const float4*>(
            raw + raw_batch_base + pos);
        minimum.x += bias[0];
        minimum.y += bias[0];
        minimum.z += bias[0];
        minimum.w += bias[0];

        #pragma unroll 4
        for (int c = 1; c < channels; ++c) {
            const float4 value = *reinterpret_cast<const float4*>(
                raw + raw_batch_base + static_cast<int64_t>(c) * spatial + pos);
            minimum.x = fminf(minimum.x, value.x + bias[c]);
            minimum.y = fminf(minimum.y, value.y + bias[c]);
            minimum.z = fminf(minimum.z, value.z + bias[c]);
            minimum.w = fminf(minimum.w, value.w + bias[c]);
        }

        const float4 result = make_float4(
            tanhf(tanhf(minimum.x)),
            tanhf(tanhf(minimum.y)),
            tanhf(tanhf(minimum.z)),
            tanhf(tanhf(minimum.w)));
        *reinterpret_cast<float4*>(out + out_batch_base + pos) = result;
    } else {
        // For spatial sizes not divisible by four, channel planes may not be
        // 16-byte aligned. Use scalar accesses, including for the final tail.
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int64_t p = pos + lane;
            if (p < spatial) {
                float minimum = raw[raw_batch_base + p] + bias[0];
                #pragma unroll 4
                for (int c = 1; c < channels; ++c) {
                    const float value =
                        raw[raw_batch_base +
                            static_cast<int64_t>(c) * spatial + p] + bias[c];
                    minimum = fminf(minimum, value);
                }
                out[out_batch_base + p] = tanhf(tanhf(minimum));
            }
        }
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t groups_per_batch = (spatial + 3) / 4;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks_per_batch =
        static_cast<int>((groups_per_batch + threads - 1) / threads);
    const dim3 grid(blocks_per_batch, static_cast<unsigned int>(batch));
    const bool vectorizable = (spatial % 4 == 0);

    fused_postprocess_kernel<<<
        grid, threads, 0,
        at::cuda::getDefaultCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            spatial,
            channels,
            groups_per_batch,
            vectorizable);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_min_tanh_vec4",
    cpp_sources=_fused_postprocess_cpp,
    cuda_sources=_fused_postprocess_cuda,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_postprocess.fused_postprocess_cuda(raw, self.conv.bias)
