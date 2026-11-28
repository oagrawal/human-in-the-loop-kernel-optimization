import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>

torch::Tensor batch_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    bool relu,
    double eps,
    double momentum);

torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

constexpr int BN_THREADS = 256;

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }
    return scratch[0];
}

// All blocks must be resident simultaneously for this grid-wide barrier.
// The host checks this using the kernel's occupancy and the device's SM count.
__device__ __forceinline__ void grid_barrier(int* counter, int grid_blocks) {
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1);
        while (atomicAdd(counter, 0) < grid_blocks) {
        }
        __threadfence();
    }
    __syncthreads();
}

__global__ void batch_norm_train_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int64_t* __restrict__ num_batches,
    float* __restrict__ output,
    float* __restrict__ partials,
    int* __restrict__ barrier_counter,
    int channels,
    int64_t spatial,
    int64_t elements_per_channel,
    int tiles,
    int64_t chunk,
    int grid_blocks,
    float eps,
    float momentum,
    bool relu) {

    __shared__ float reduce_scratch[BN_THREADS];

    const int channel = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    const int tid = threadIdx.x;
    const int64_t begin = static_cast<int64_t>(tile) * chunk;
    const int64_t end = min(begin + chunk, elements_per_channel);

    float local_sum = 0.0f;
    float local_sq_sum = 0.0f;

    for (int64_t q = begin + tid; q < end; q += blockDim.x) {
        const int64_t n = q / spatial;
        const int64_t spatial_idx = q - n * spatial;
        const int64_t offset =
            n * static_cast<int64_t>(channels) * spatial +
            static_cast<int64_t>(channel) * spatial + spatial_idx;
        const float value = x[offset];
        local_sum += value;
        local_sq_sum += value * value;
    }

    const float tile_sum = block_sum(local_sum, reduce_scratch);
    const float tile_sq_sum = block_sum(local_sq_sum, reduce_scratch);

    const int64_t partial_idx =
        (static_cast<int64_t>(channel) * tiles + tile) * 2;
    if (tid == 0) {
        partials[partial_idx] = tile_sum;
        partials[partial_idx + 1] = tile_sq_sum;

        // Increment once per training forward, before the grid barrier so
        // every block observes the updated count when momentum is None.
        if (channel == 0 && tile == 0) {
            *num_batches += 1;
        }
    }
    __syncthreads();

    grid_barrier(barrier_counter, grid_blocks);

    float channel_sum = 0.0f;
    float channel_sq_sum = 0.0f;
    for (int t = 0; t < tiles; ++t) {
        const int64_t p = (static_cast<int64_t>(channel) * tiles + t) * 2;
        channel_sum += partials[p];
        channel_sq_sum += partials[p + 1];
    }

    const float inv_m = 1.0f / static_cast<float>(elements_per_channel);
    const float mean = channel_sum * inv_m;
    const float variance =
        fmaxf(channel_sq_sum * inv_m - mean * mean, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    if (tile == 0 && tid == 0) {
        float factor = momentum;
        if (factor < 0.0f) {
            factor = 1.0f / static_cast<float>(*num_batches);
        }

        const float unbiased_var =
            elements_per_channel > 1
                ? variance * (static_cast<float>(elements_per_channel) /
                              static_cast<float>(elements_per_channel - 1))
                : variance;
        running_mean[channel] =
            (1.0f - factor) * running_mean[channel] + factor * mean;
        running_var[channel] =
            (1.0f - factor) * running_var[channel] + factor * unbiased_var;
    }

    for (int64_t q = begin + tid; q < end; q += blockDim.x) {
        const int64_t n = q / spatial;
        const int64_t spatial_idx = q - n * spatial;
        const int64_t offset =
            n * static_cast<int64_t>(channels) * spatial +
            static_cast<int64_t>(channel) * spatial + spatial_idx;

        float value =
            (x[offset] - mean) * inv_std * weight[channel] + bias[channel];
        if (relu && value < 0.0f) {
            value = 0.0f;
        }
        output[offset] = value;
    }
}

__global__ void batch_norm_eval_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    float* __restrict__ output,
    int channels,
    int64_t spatial,
    int64_t elements_per_channel,
    int64_t total,
    float eps,
    bool relu) {

    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int channel =
        static_cast<int>((idx / spatial) % channels);
    const float inv_std = rsqrtf(running_var[channel] + eps);
    float value =
        (x[idx] - running_mean[channel]) * inv_std * weight[channel] +
        bias[channel];

    if (relu && value < 0.0f) {
        value = 0.0f;
    }
    output[idx] = value;
}

torch::Tensor batch_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor num_batches_tracked,
    bool training,
    bool relu,
    double eps,
    double momentum) {

    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(input.dim() == 4 && input.is_contiguous(),
                "input must be contiguous NCHW");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda(),
                "affine tensors must be CUDA");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int channels = static_cast<int>(input.size(1));
    const int64_t spatial = input.size(2) * input.size(3);
    const int64_t elements_per_channel = input.size(0) * spatial;
    const int64_t total = input.numel();
    auto output = torch::empty_like(input);
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    if (training) {
        TORCH_CHECK(elements_per_channel > 1,
                    "BatchNorm training requires more than one value per channel");

        int active_blocks = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, batch_norm_train_kernel, BN_THREADS, 0));

        cudaDeviceProp prop;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, input.get_device()));
        const int64_t max_resident_blocks =
            static_cast<int64_t>(active_blocks) * prop.multiProcessorCount;
        TORCH_CHECK(active_blocks > 0 && channels <= max_resident_blocks,
                    "BatchNorm grid exceeds the resident block limit");

        const int desired_tiles =
            static_cast<int>((elements_per_channel + 2047) / 2048);
        const int max_tiles =
            static_cast<int>(max_resident_blocks / channels);
        const int tiles = std::max(1, std::min(desired_tiles, max_tiles));
        const int64_t chunk = (elements_per_channel + tiles - 1) / tiles;
        const int grid_blocks = channels * tiles;

        auto partials = torch::empty(
            {channels, tiles, 2}, input.options());
        auto counter = torch::empty(
            {1}, input.options().dtype(torch::kInt32));
        C10_CUDA_CHECK(cudaMemsetAsync(
            counter.data_ptr<int>(), 0, sizeof(int), stream));

        batch_norm_train_kernel<<<grid_blocks, BN_THREADS, 0, stream>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            num_batches_tracked.data_ptr<int64_t>(),
            output.data_ptr<float>(),
            partials.data_ptr<float>(),
            counter.data_ptr<int>(),
            channels,
            spatial,
            elements_per_channel,
            tiles,
            chunk,
            grid_blocks,
            static_cast<float>(eps),
            static_cast<float>(momentum),
            relu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>((total + 255) / 256);
        batch_norm_eval_kernel<<<blocks, 256, 0, stream>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            running_var.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial,
            elements_per_channel,
            total,
            static_cast<float>(eps),
            relu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}

__global__ void residual_relu_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t size) {

    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        const float sum = a[idx] + b[idx];
        out[idx] = (sum < 0.0f) ? 0.0f : sum;
    }
}

torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "inputs must be contiguous");

    auto out = torch::empty(a.sizes(), a.options());
    const int64_t size = a.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);
    residual_relu_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="residual_relu_fused_batch_norm_ext",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["batch_norm_cuda", "residual_relu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class FastBatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        if not self.track_running_stats or not self.affine:
            raise RuntimeError(
                "FastBatchNorm2d expects affine parameters and running stats"
            )

        momentum = -1.0 if self.momentum is None else float(self.momentum)
        return _ext.batch_norm_cuda(
            x,
            self.weight,
            self.bias,
            self.running_mean,
            self.running_var,
            self.num_batches_tracked,
            self.training,
            False,
            float(self.eps),
            momentum,
        )


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = FastBatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = FastBatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels * self.expansion,
                kernel_size=1,
                stride=stride,
                bias=False,
            ),
            FastBatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

    def forward(self, x):
        out = self.conv1(x)
        out = _ext.batch_norm_cuda(
            out,
            self.bn1.weight,
            self.bn1.bias,
            self.bn1.running_mean,
            self.bn1.running_var,
            self.bn1.num_batches_tracked,
            self.bn1.training,
            True,
            float(self.bn1.eps),
            -1.0 if self.bn1.momentum is None else float(self.bn1.momentum),
        )

        out = self.conv2(out)
        out = self.bn2(out)

        identity = self.downsample(x)
        return _ext.residual_relu_cuda(out, identity)
