import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
torch::Tensor layer_norm_fused_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);
"""

_layer_norm_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

constexpr int kBlockSize = 256;

__global__ void layer_norm_fused_row_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;
    const float anchor = x[base];

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;

    const int vec_count = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    for (int v = tid; v < vec_count; v += blockDim.x) {
        const float4 a = x4[v];
        const float d0 = a.x - anchor;
        const float d1 = a.y - anchor;
        const float d2 = a.z - anchor;
        const float d3 = a.w - anchor;
        s0 += d0;
        s1 += d1;
        s2 += d2;
        s3 += d3;
        q0 += d0 * d0;
        q1 += d1 * d1;
        q2 += d2 * d2;
        q3 += d3 * d3;
    }

    for (int i = vec_count * 4 + tid; i < n; i += blockDim.x) {
        const float d = x[base + i] - anchor;
        s0 += d;
        q0 += d * d;
    }

    __shared__ float shared_sum[kBlockSize];
    __shared__ float shared_sq[kBlockSize];
    shared_sum[tid] = (s0 + s1) + (s2 + s3);
    shared_sq[tid] = (q0 + q1) + (q2 + q3);
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sq[tid] += shared_sq[tid + stride];
        }
        __syncthreads();
    }

    const float mean_delta = shared_sum[0] / static_cast<float>(n);
    const float mean = anchor + mean_delta;
    const float m2 = fmaxf(shared_sq[0] - shared_sum[0] * mean_delta, 0.0f);
    const float inv_std = rsqrtf(m2 / static_cast<float>(n) + eps);

    float4* y4 = reinterpret_cast<float4*>(output + base);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    for (int v = tid; v < vec_count; v += blockDim.x) {
        const float4 a = x4[v];
        const float4 w = w4[v];
        const float4 b = b4[v];
        float4 y;
        y.x = (a.x - mean) * inv_std * w.x + b.x;
        y.y = (a.y - mean) * inv_std * w.y + b.y;
        y.z = (a.z - mean) * inv_std * w.z + b.z;
        y.w = (a.w - mean) * inv_std * w.w + b.w;
        y4[v] = y;
    }

    for (int i = vec_count * 4 + tid; i < n; i += blockDim.x) {
        const int index = base + i;
        const float normalized = (x[index] - mean) * inv_std;
        output[index] = normalized * weight[i] + bias[i];
    }
}

torch::Tensor layer_norm_fused_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(weight.numel());
    const int rows = static_cast<int>(x.numel() / n);
    auto output = torch::empty_like(x);

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    layer_norm_fused_row_kernel<<<rows, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="fused_row_layer_norm_optimized",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda,
    functions=["layer_norm_fused_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        weight = self.ln.weight.contiguous()
        bias = self.ln.bias.contiguous()
        return _layer_norm_module.layer_norm_fused_cuda(
            x, weight, bias, self.ln.eps
        )
