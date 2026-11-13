import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

clamp_softmax_scale_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void find_max_kernel(
    const float* __restrict__ x,
    float* __restrict__ max_vals,
    float clamp_min,
    float clamp_max,
    int batch_size,
    int channels,
    int spatial_size)
{
    int bc = blockIdx.x;
    int b = bc / channels;
    int c = bc % channels;
    int base_idx = b * channels * spatial_size + c * spatial_size;
    int stride = blockDim.x;

    float local_max = -1e30f;
    for (int i = threadIdx.x; i < spatial_size; i += stride) {
        float val = x[base_idx + i];
        val = fmaxf(fminf(val, clamp_max), clamp_min);
        if (val > local_max) local_max = val;
    }

    extern __shared__ float sdata[];
    sdata[threadIdx.x] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        max_vals[bc] = sdata[0];
    }
}

__global__ void softmax_scale_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ scale,
    const float* __restrict__ max_vals,
    float clamp_min,
    float clamp_max,
    int batch_size,
    int channels,
    int spatial_size)
{
    int bc = blockIdx.x;
    int b = bc / channels;
    int c = bc % channels;
    int base_idx = b * channels * spatial_size + c * spatial_size;
    float max_val = max_vals[bc];
    float s = scale[c];
    int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < spatial_size; i += stride) {
        float val = x[base_idx + i];
        val = fmaxf(fminf(val, clamp_max), clamp_min);
        val = expf(val - max_val);
        sum += val;
    }

    extern __shared__ float sdata[];
    sdata[threadIdx.x] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float inv_sum = (sdata[0] > 0.0f) ? 1.0f / sdata[0] : 0.0f;
        for (int i = 0; i < spatial_size; i++) {
            float val = x[base_idx + i];
            val = fmaxf(fminf(val, clamp_max), clamp_min);
            val = expf(val - max_val) * inv_sum * s;
            out[base_idx + i] = val;
        }
    }
}

torch::Tensor clamp_softmax_scale_cuda(torch::Tensor x, torch::Tensor scale, float clamp_min, float clamp_max) {
    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto spatial_size = x.numel() / (batch_size * channels);

    auto out = torch::empty_like(x);
    auto max_vals = torch::zeros({batch_size * channels}, x.options());

    int num_blocks = batch_size * channels;
    int block_size = 256;
    size_t shared_mem = block_size * sizeof(float);

    find_max_kernel<<<num_blocks, block_size, shared_mem>>>(
        x.data_ptr<float>(), max_vals.data_ptr<float>(),
        clamp_min, clamp_max, batch_size, channels, spatial_size
    );

    softmax_scale_kernel<<<num_blocks, block_size, shared_mem>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), scale.data_ptr<float>(),
        max_vals.data_ptr<float>(), clamp_min, clamp_max,
        batch_size, channels, spatial_size
    );

    return out;
}
"""

clamp_softmax_scale_cpp = "torch::Tensor clamp_softmax_scale_cuda(torch::Tensor x, torch::Tensor scale, float clamp_min, float clamp_max);"

clamp_softmax_scale = load_inline(
    name="clamp_softmax_scale",
    cpp_sources=clamp_softmax_scale_cpp,
    cuda_sources=clamp_softmax_scale_source,
    functions=["clamp_softmax_scale_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))
        self.clamp_softmax_scale = clamp_softmax_scale

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        b, c, d, h, w = x.shape
        x_flat = x.view(b, c, -1)
        x_out = self.clamp_softmax_scale.clamp_softmax_scale_cuda(x_flat, self.scale.view(-1), self.clamp_min, self.clamp_max)
        x_out = x_out.view(b, c, d, h, w)
        return x_out