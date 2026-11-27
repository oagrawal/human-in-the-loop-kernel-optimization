import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = load_inline(
    name="fused_min_tanh_vectorized_ext",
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

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t plane,
    int64_t groups_per_batch,
    int64_t total_groups,
    bool vector_aligned) {
    const int64_t group =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= total_groups) return;

    const int64_t batch = group / groups_per_batch;
    const int64_t spatial = (group % groups_per_batch) * 4;
    const int64_t x_batch_base = batch * channels * plane;
    const int64_t out_base = batch * plane + spatial;

    if (vector_aligned) {
        const float4* x0 = reinterpret_cast<const float4*>(
            x + x_batch_base + spatial);
        float b = bias[0];
        float4 v = *x0;
        v.x += b;
        v.y += b;
        v.z += b;
        v.w += b;

        for (int c = 1; c < channels; ++c) {
            const float4 value = *reinterpret_cast<const float4*>(
                x + x_batch_base + static_cast<int64_t>(c) * plane + spatial);
            b = bias[c];
            v.x = fminf(v.x, value.x + b);
            v.y = fminf(v.y, value.y + b);
            v.z = fminf(v.z, value.z + b);
            v.w = fminf(v.w, value.w + b);
        }

        v.x = tanhf(tanhf(v.x));
        v.y = tanhf(tanhf(v.y));
        v.z = tanhf(tanhf(v.z));
        v.w = tanhf(tanhf(v.w));
        *reinterpret_cast<float4*>(out + out_base) = v;
        return;
    }

    const int64_t x_spatial_base = x_batch_base + spatial;
    if (spatial + 3 < plane) {
        float v0 = x[x_spatial_base] + bias[0];
        float v1 = x[x_spatial_base + 1] + bias[0];
        float v2 = x[x_spatial_base + 2] + bias[0];
        float v3 = x[x_spatial_base + 3] + bias[0];

        for (int c = 1; c < channels; ++c) {
            const int64_t offset =
                x_spatial_base + static_cast<int64_t>(c) * plane;
            const float b = bias[c];
            v0 = fminf(v0, x[offset] + b);
            v1 = fminf(v1, x[offset + 1] + b);
            v2 = fminf(v2, x[offset + 2] + b);
            v3 = fminf(v3, x[offset + 3] + b);
        }

        out[out_base]     = tanhf(tanhf(v0));
        out[out_base + 1] = tanhf(tanhf(v1));
        out[out_base + 2] = tanhf(tanhf(v2));
        out[out_base + 3] = tanhf(tanhf(v3));
    } else {
        for (int lane = 0; lane < 4; ++lane) {
            const int64_t s = spatial + lane;
            if (s < plane) {
                float v = x[x_batch_base + s] + bias[0];
                for (int c = 1; c < channels; ++c) {
                    const float value =
                        x[x_batch_base + static_cast<int64_t>(c) * plane + s]
                        + bias[c];
                    v = fminf(v, value);
                }
                out[out_base + lane] = tanhf(tanhf(v));
            }
        }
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
    TORCH_CHECK(bias.numel() == x.size(1), "bias size must match channels");

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t plane = x.size(2) * x.size(3);
    const bool vector_aligned = (plane % 4 == 0);
    const int64_t groups_per_batch = (plane + 3) / 4;
    const int64_t total_groups = n * groups_per_batch;

    auto out = torch::empty({n, 1, x.size(2), x.size(3)}, x.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_groups + threads - 1) / threads);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        plane,
        groups_per_batch,
        total_groups,
        vector_aligned);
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
