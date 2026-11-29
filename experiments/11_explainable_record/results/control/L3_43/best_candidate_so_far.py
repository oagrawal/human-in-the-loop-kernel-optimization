import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void bias_add_kernel(float* output, const float* bias, int count, int N) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    output[idx] += bias[idx % N];
  }
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
              "linear_cuda expects CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
              weight.scalar_type() == torch::kFloat32 &&
              bias.scalar_type() == torch::kFloat32,
              "linear_cuda expects FP32 tensors");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
              "linear_cuda expects contiguous tensors");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2,
              "linear_cuda expects 2D input and weight");

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));
  TORCH_CHECK(weight.size(1) == K && bias.numel() == N,
              "incompatible linear dimensions");

  auto output = at::mm(x, weight.transpose(0, 1));

  const int count = M * N;
  if (count > 0) {
    constexpr int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    bias_add_kernel<<<blocks, threads, 0, stream>>>(
        output.data_ptr<float>(), bias.data_ptr<float>(), count, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return output;
}
"""

_linear_extension = load_inline(
    name="fp32_cublas_linear_extension",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["linear_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()

        # Allow FP32 matrix multiplications to use TF32 Tensor Cores.
        torch.backends.cuda.matmul.allow_tf32 = True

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

    def _linear(self, x, layer):
        B, T, C = x.shape
        x_2d = x.contiguous().view(B * T, C)
        result = _linear_extension.linear_cuda(x_2d, layer.weight, layer.bias)
        return result.view(B, T, -1)

    def forward(self, x):
        B, T, C = x.size()

        q, k, v = self._linear(x, self.c_attn).split(self.n_embd, dim=2)
        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_size))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self._linear(y, self.c_proj)
        return self.resid_dropout(y)
