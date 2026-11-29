import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_EXT = None


def _get_extension():
    global _EXT
    if _EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor scale_packed_q_cuda(torch::Tensor qkv, double scale, int64_t C);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("scale_packed_q", &scale_packed_q_cuda,
                  "Scale Q values in a packed QKV tensor");
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cstdint>

        __global__ void scale_packed_q_kernel(
            float* __restrict__ qkv,
            int64_t count,
            int64_t C,
            float scale)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < count && (idx % (3 * C)) < C) {
                qkv[idx] *= scale;
            }
        }

        torch::Tensor scale_packed_q_cuda(
            torch::Tensor qkv, double scale, int64_t C)
        {
            TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
            TORCH_CHECK(qkv.scalar_type() == at::kFloat, "qkv must be float32");
            TORCH_CHECK(qkv.is_contiguous(), "qkv must be contiguous");
            TORCH_CHECK(C > 0, "C must be positive");
            TORCH_CHECK(qkv.size(-1) == 3 * C, "last dimension must be 3*C");

            c10::cuda::CUDAGuard device_guard(qkv.device());
            const int64_t count = qkv.numel();
            constexpr int threads = 256;
            const int blocks = static_cast<int>((count + threads - 1) / threads);

            scale_packed_q_kernel<<<
                blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    qkv.data_ptr<float>(),
                    count,
                    C,
                    static_cast<float>(scale));

            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return qkv;
        }
        """

        _EXT = load_inline(
            name="packed_q_scale_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0

        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        self.n_head = n_head
        self.n_embd = n_embd
        self._fused_ops = _get_extension()

    def forward(self, x):
        B, T, C = x.shape
        head_size = C // self.n_head

        qkv = self.c_attn(x)
        qkv = self._fused_ops.scale_packed_q(
            qkv, 1.0 / (head_size ** 0.5), C
        )
        q, k, v = qkv.split(C, dim=2)

        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        dropout_p = self.attn_dropout.p if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
            scale=1.0,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))
