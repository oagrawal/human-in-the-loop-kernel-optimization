import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

# Inline CUDA kernels for GELU and LayerNorm
cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_kernel(const float* x, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float xi = x[i];
        float cube = xi * xi * xi;
        float inner = sqrtf(2.0f / M_PI) * (xi + 0.044715f * cube);
        out[i] = 0.5f * xi * (1.0f + tanhf(inner));
    }
}

__global__ void layer_norm_kernel(const float* x, float* out, float* gamma, float* beta, float eps, int N, int C) {
    int tid = threadIdx.x;
    int idx = blockIdx.x;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    int base = idx * C;

    for (int i = tid; i < C; i += blockDim.x) {
        float val = x[base + i];
        sum += val;
        sum_sq += val * val;
    }

    extern __shared__ float sdata[];
    sdata[tid] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / C;

    sdata[tid + blockDim.x] = sum_sq;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid + blockDim.x] += sdata[tid + blockDim.x + s];
        __syncthreads();
    }
    float var = sdata[blockDim.x] / C - mean * mean;
    float std = sqrtf(var + eps);

    for (int i = tid; i < C; i += blockDim.x) {
        float val = (x[base + i] - mean) / std;
        out[base + i] = val * gamma[i] + beta[i];
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int N = x.numel();
    const int block_size = 256;
    const int num_blocks = (N + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}

torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps) {
    auto out = torch::empty_like(x);
    int N = x.size(0);
    int C = x.size(1);
    const int block_size = 256;
    size_t shared_mem_size = 2 * block_size * sizeof(float);
    layer_norm_kernel<<<N, block_size, shared_mem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), eps, N, C);
    return out;
}
"""

cpp_sources = (
    "torch::Tensor gelu_cuda(torch::Tensor x);"
    "torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps);"
)

# Compile custom CUDA operators
custom_ops = load_inline(
    name="custom_transformer_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["gelu_cuda", "layer_norm_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """Optimized Transformer block with custom CUDA operators for GELU and LayerNorm"""

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = NewGELU(),
            dropout = nn.Dropout(resid_pdrop),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x))))

        # Register custom CUDA ops
        self.gelu_cuda = custom_ops.gelu_cuda
        self.layer_norm_cuda = custom_ops.layer_norm_cuda
        self.ln_eps = 1e-5

    def forward(self, x):
        # Custom LayerNorm for ln_1
        ln1_out = self.layer_norm_cuda(x.contiguous(), self.attn.ln_1.weight, self.attn.ln_1.bias, self.ln_eps)
        attn_out = self.attn(ln1_out)
        x = x + attn_out

        # Custom LayerNorm for ln_2
        ln2_out = self.layer_norm_cuda(x.contiguous(), self.ln_2.weight, self.ln_2.bias, self.ln_eps)
        
        # Custom GELU fused into MLP forward path
        mlp_in = self.mlp.c_fc(ln2_out)
        mlp_gelu = self.gelu_cuda(mlp_in.contiguous())
        mlp_out = self.mlp.c_proj(mlp_gelu)
        mlp_out = self.mlp.dropout(mlp_out)
        
        x = x + mlp_out
        return x


class NewGELU(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        super(NewGELU, self).__init__()
    
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class CausalSelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the end.
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd
        # LayerNorm for attention input (used in optimized version)
        self.ln_1 = nn.LayerNorm(n_embd)

    def forward(self, x):
        B, T, C = x.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # causal self-attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


def get_inputs():
    batch_size = 128
    max_seqlen = 1024
    seq_len = 512
    n_embd = 768
    n_head = 8
    attn_pdrop = 0.0
    resid_pdrop = 0.0
    return [torch.rand(batch_size, seq_len, n_embd)]


def get_init_inputs():
    batch_size = 128
    max_seqlen = 1024
    seq_len = 512
    n_embd = 768
    n_head = 8
    attn_pdrop = 0.0
    resid_pdrop = 0.0
    return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]