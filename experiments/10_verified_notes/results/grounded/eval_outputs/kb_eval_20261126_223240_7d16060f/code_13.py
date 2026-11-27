import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = load_inline(
    name="fused_min_tanh_vec4_ext",
    cpp_sources=r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh", &fused_min_tanh_cuda);
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float4 min4(float4 a, float4 b) {
    return make_float4(
        fminf(a.x, b.x),
        fminf(a.y, b.y),
        fminf(a.z, b.z),
        fminf(a.w, b.w));
}

__device__ __forceinline__ float4 tanh4(float4 a) {
    return make_float4(
        tanhf(a.x),
        tanhf(a.y),
        tanhf(a.z),
        tanhf(a.w));
}

__global__ void fused_min_tanh_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t plane,
    int64_t total) {
    const int64_t group =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if ((plane & 3) == 0 && group < total / 4) {
        const int64_t groups_per_batch = plane / 4;
        const int64_t batch = group / groups_per_batch;
        const int64_t spatial = (group % groups_per_batch) * 4;
        const int64_t base =
            batch * static_cast<int64_t>(channels) * plane + spatial;

        float4 v = make_float4(bias[0], bias[0], bias[0], bias[0]);
        const float4 x0 = *reinterpret_cast<const float4*>(x + base);
        v = make_float4(
            x0.x + v.x, x0.y + v.y, x0.z + v.z, x0.w + v.w);

        for (int c = 1; c < channels; ++c) {
            const float4 xc = *reinterpret_cast<const float4*>(
                x + base + static_cast<int64_t>(c) * plane);
            const float b = bias[c];
            const float4 value =
                make_float4(xc.x + b, xc.y + b, xc.z + b, xc.w + b);
            v = min4(v, value);
        }

        v = tanh4(tanh4(v));
        *reinterpret_cast<float4*>(out + batch * plane + spatial) = v;
        return;
    }

    // Scalar handling also covers planes that are not divisible by four.
    for (int lane = 0; lane < 4; ++lane) {
        const int64_t idx = group * 4 + lane;
        if (idx >= total) {
            continue;
        }

        const int64_t batch = idx / plane;
        const int64_t spatial = idx % plane;
        const int64_t base =
            batch * static_cast<int64_t>(channels) * plane + spatial;

        float v = x[base] + bias[0];
        for (int c = 1; c < channels; ++c) {
            const float value =
                x[base + static_cast<int64_t>(c) * plane] + bias[c];
            v = fminf(v, value);
        }
        out[idx] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1),
                "bias size must match channels");

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t plane = x.size(2) * x.size(3);
    const int64_t total = n * plane;

    auto out = torch::empty({n, 1, x.size(2), x.size(3)}, x.options());
    if (total == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int64_t groups = (total + 3) / 4;
    const int blocks = static_cast<int>((groups + threads - 1) / threads);

    fused_min_tanh_vec4_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            plane,
            total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
""",
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = self.conv._conv_forward(x, self.conv.weight, None)
        return _ext.fused_min_tanh(conv_out, self.conv.bias)
