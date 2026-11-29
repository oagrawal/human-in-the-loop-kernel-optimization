import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor causal_softmax(torch::Tensor scores, int64_t seqlen, double scale);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

__device__ __forceinline__ float warp_reduce_max(float value) {
    const unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(mask, value, offset));
    }
    return value;
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
    const unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}

__global__ void causal_softmax_warp_reduce_kernel(
    const float* __restrict__ scores,
    float* __restrict__ output,
    int seqlen,
    float scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int query_pos = row % seqlen;
    const int64_t row_start = static_cast<int64_t>(row) * seqlen;

    // One partial per warp; the first warp combines the eight partials.
    __shared__ float warp_partials[8];
    __shared__ float shared_row_max;
    __shared__ float shared_inv_sum;

    float local_max = -INFINITY;
    for (int col = tid; col <= query_pos; col += blockDim.x) {
        local_max = fmaxf(local_max, scores[row_start + col] * scale);
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
        warp_partials[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0) {
        float block_max = lane < 8 ? warp_partials[lane] : -INFINITY;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) {
            shared_row_max = block_max;
        }
    }
    __syncthreads();

    const float row_max = shared_row_max;
    float local_sum = 0.0f;
    for (int col = tid; col <= query_pos; col += blockDim.x) {
        local_sum += expf(scores[row_start + col] * scale - row_max);
    }

    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        warp_partials[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < 8 ? warp_partials[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            shared_inv_sum = 1.0f / block_sum;
        }
    }
    __syncthreads();

    const float inv_sum = shared_inv_sum;
    for (int col = tid; col < seqlen; col += blockDim.x) {
        const int64_t index = row_start + col;
        output[index] = col <= query_pos
            ? expf(scores[index] * scale - row_max) * inv_sum
            : 0.0f;
    }
}

torch::Tensor causal_softmax(
    torch::Tensor scores,
    int64_t seqlen,
    double scale) {
    TORCH_CHECK(scores.is_cuda(), "scores must be a CUDA tensor");
    TORCH_CHECK(scores.scalar_type() == torch::kFloat32,
                "causal_softmax expects float32 scores");
    TORCH_CHECK(scores.is_contiguous(), "scores must be contiguous");
    TORCH_CHECK(seqlen > 0, "seqlen must be positive");
    TORCH_CHECK(scores.numel() % seqlen == 0,
                "scores must contain an integer number of rows");

    auto output = torch::empty_like(scores);
    const int64_t rows = scores.numel() / seqlen;

    causal_softmax_warp_reduce_kernel<<<
        static_cast<unsigned int>(rows),
        256,
        0,
        at::cuda::getCurrentCUDAStream().stream()>>>(
            scores.data_ptr<float>(),
            output.data_ptr<float>(),
            static_cast<int>(seqlen),
            static_cast<float>(scale));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_CUDA_EXT = None


def _get_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None:
        _CUDA_EXT = load_inline(
            name="causal_softmax_warp_reduce_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["causal_softmax"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _CUDA_EXT


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0

        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)

        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_seqlen, max_seqlen)).view(
                1, 1, max_seqlen, max_seqlen
            ),
        )
        self.n_head = n_head
        self.n_embd = n_embd
        self._cuda_ext = _get_cuda_ext()

    def forward(self, x):
        batch, seqlen, channels = x.shape
        head_dim = channels // self.n_head

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(batch, seqlen, self.n_head, head_dim).transpose(1, 2)
        k = k.view(batch, seqlen, self.n_head, head_dim).transpose(1, 2)
        v = v.view(batch, seqlen, self.n_head, head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        att = self._cuda_ext.causal_softmax(
            scores.contiguous(), seqlen, 1.0 / math.sqrt(head_dim)
        )
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(batch, seqlen, channels)
        y = self.c_proj(y)
        return self.resid_dropout(y)
