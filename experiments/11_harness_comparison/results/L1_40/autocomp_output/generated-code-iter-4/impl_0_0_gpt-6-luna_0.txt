import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
torch::Tensor layer_norm_cuda(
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

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;

__device__ __forceinline__ void merge_welford(
    float& mean_a, float& m2_a, int& count_a,
    float mean_b, float m2_b, int count_b) {
    if (count_b == 0) return;
    if (count_a == 0) {
        mean_a = mean_b;
        m2_a = m2_b;
        count_a = count_b;
        return;
    }

    const int total = count_a + count_b;
    const float delta = mean_b - mean_a;
    m2_a += m2_b + delta * delta *
        ((float)count_a * (float)count_b / (float)total);
    mean_a += delta * ((float)count_b / (float)total);
    count_a = total;
}

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_mean,
    float* __restrict__ partial_m2,
    int n,
    int n_tiles) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;
    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int base = row * n + tile_start;
    const int tid = threadIdx.x;

    // Center around an input value so the sum-of-squares calculation is
    // performed on small differences rather than large global moments.
    const float anchor = x[base];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;

    if ((base & 3) == 0) {
        const int vec_count = tile_len / 4;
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

        for (int i = vec_count * 4 + tid; i < tile_len; i += blockDim.x) {
            const float d = x[base + i] - anchor;
            s0 += d;
            q0 += d * d;
        }
    } else {
        for (int i = tid; i < tile_len; i += blockDim.x) {
            const float d = x[base + i] - anchor;
            s0 += d;
            q0 += d * d;
        }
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

    if (tid == 0) {
        const float sum = shared_sum[0];
        const float mean_delta = sum / (float)tile_len;
        const float m2 = fmaxf(shared_sq[0] - sum * mean_delta, 0.0f);
        const int stats_index = row * n_tiles + tile;
        partial_mean[stats_index] = anchor + mean_delta;
        partial_m2[stats_index] = m2;
    }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ partial_mean,
    const float* __restrict__ partial_m2,
    float* __restrict__ output,
    int n,
    int n_tiles,
    float eps) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;
    const int tid = threadIdx.x;

    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;

    for (int p = tid; p < n_tiles; p += blockDim.x) {
        const int start = p * kTileSize;
        const int remaining = n - start;
        const int tile_count = remaining < kTileSize ? remaining : kTileSize;
        const int stats_index = row * n_tiles + p;
        merge_welford(
            mean, m2, count,
            partial_mean[stats_index], partial_m2[stats_index], tile_count);
    }

    __shared__ float shared_mean[kBlockSize];
    __shared__ float shared_m2[kBlockSize];
    __shared__ int shared_count[kBlockSize];

    shared_mean[tid] = mean;
    shared_m2[tid] = m2;
    shared_count[tid] = count;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_welford(
                shared_mean[tid], shared_m2[tid], shared_count[tid],
                shared_mean[tid + stride], shared_m2[tid + stride],
                shared_count[tid + stride]);
        }
        __syncthreads();
    }

    const float inv_std = rsqrtf(shared_m2[0] / (float)n + eps);
    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int base = row * n + tile_start;

    if ((base & 3) == 0) {
        const int vec_count = tile_len / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight + tile_start);
        const float4* b4 = reinterpret_cast<const float4*>(bias + tile_start);
        float4* y4 = reinterpret_cast<float4*>(output + base);

        for (int v = tid; v < vec_count; v += blockDim.x) {
            const float4 a = x4[v];
            const float4 w = w4[v];
            const float4 b = b4[v];
            float4 y;
            y.x = (a.x - shared_mean[0]) * inv_std * w.x + b.x;
            y.y = (a.y - shared_mean[0]) * inv_std * w.y + b.y;
            y.z = (a.z - shared_mean[0]) * inv_std * w.z + b.z;
            y.w = (a.w - shared_mean[0]) * inv_std * w.w + b.w;
            y4[v] = y;
        }

        for (int i = vec_count * 4 + tid; i < tile_len; i += blockDim.x) {
            const int param_index = tile_start + i;
            const float normalized = (x[base + i] - shared_mean[0]) * inv_std;
            output[base + i] =
                normalized * weight[param_index] + bias[param_index];
        }
    } else {
        for (int i = tid; i < tile_len; i += blockDim.x) {
            const int param_index = tile_start + i;
            const float normalized = (x[base + i] - shared_mean[0]) * inv_std;
            output[base + i] =
                normalized * weight[param_index] + bias[param_index];
        }
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(weight.numel());
    const int rows = static_cast<int>(x.numel() / n);
    const int n_tiles = (n + kTileSize - 1) / kTileSize;

    auto output = torch::empty_like(x);
    auto partial_mean = torch::empty({rows, n_tiles}, x.options());
    auto partial_m2 = torch::empty({rows, n_tiles}, x.options());

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const int grid_size = rows * n_tiles;

    partial_stats_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        partial_mean.data_ptr<float>(),
        partial_m2.data_ptr<float>(),
        n,
        n_tiles);

    normalize_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        partial_mean.data_ptr<float>(),
        partial_m2.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        n_tiles,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="large_row_layer_norm_cuda_graph",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda,
    functions=["layer_norm_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

        self._graph = None
        self._graph_output = None
        self._graph_input = None
        self._graph_key = None

    def _make_graph_key(self, x, weight, bias):
        return (
            x.data_ptr(),
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
            x.device,
            weight.data_ptr(),
            bias.data_ptr(),
            self.ln.eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        weight = self.ln.weight.contiguous()
        bias = self.ln.bias.contiguous()
        key = self._make_graph_key(x, weight, bias)

        if self._graph is None or key != self._graph_key:
            # Warm up the kernels before capture, using a separate stream.
            current_stream = torch.cuda.current_stream(x.device)
            warmup_stream = torch.cuda.Stream(device=x.device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream):
                _layer_norm_module.layer_norm_cuda(
                    x, weight, bias, self.ln.eps
                )
            current_stream.wait_stream(warmup_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = _layer_norm_module.layer_norm_cuda(
                    x, weight, bias, self.ln.eps
                )

            self._graph = graph
            self._graph_output = graph_output
            # Keep the captured input storage alive; the graph uses its address.
            self._graph_input = x
            self._graph_key = key

        self._graph.replay()
        return self._graph_output
