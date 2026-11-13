import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_mha_residual_kernel(
    const float* x, const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    float* out, float scale, int seq_len, int embed_dim, int num_heads, int batch_size) {
    
    int head_dim = embed_dim / num_heads;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * batch_size * embed_dim;
    if (idx >= total) return;

    int head_idx = idx / (seq_len * batch_size * head_dim);
    int rest = idx % (seq_len * batch_size * head_dim);
    int batch_idx = rest / (seq_len * head_dim);
    rest = rest % (seq_len * head_dim);
    int seq_idx = rest / head_dim;
    int head_val_idx = rest % head_dim;

    float q_val = 0.0f;
    int w_offset = head_idx * embed_dim * head_dim;
    for (int c = 0; c < head_dim; ++c) {
        int c_global = head_idx * head_dim + c;
        float x_val = x[(seq_idx * batch_size + batch_idx) * embed_dim + c_global];
        q_val += x_val * w_q[w_offset + c_global * head_dim + c];
    }

    float max_attn = -1e9f;
    for (int j = 0; j < seq_len; ++j) {
        float k_val = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            int c_global = head_idx * head_dim + c;
            float x_val = x[(j * batch_size + batch_idx) * embed_dim + c_global];
            k_val += x_val * w_k[w_offset + c_global * head_dim + c];
        }
        float score = q_val * k_val * scale;
        if (score > max_attn) max_attn = score;
    }
    
    float exp_sum = 0.0f;
    float out_val = 0.0f;
    for (int j = 0; j < seq_len; ++j) {
        float k_val = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            int c_global = head_idx * head_dim + c;
            float x_val = x[(j * batch_size + batch_idx) * embed_dim + c_global];
            k_val += x_val * w_k[w_offset + c_global * head_dim + c];
        }
        float score = q_val * k_val * scale;
        float exp_val = expf(score - max_attn);
        exp_sum += exp_val;
        
        float v_val = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
            int c_global = head_idx * head_dim + c;
            float x_val = x[(j * batch_size + batch_idx) * embed_dim + c_global];
            v_val += x_val * w_v[w_offset + c_global * head_dim + c];
        }
        out_val += exp_val * v_val;
    }
    out_val /= exp_sum;

    float proj_val = 0.0f;
    for (int c = 0; c < head_dim; ++c) {
        int c_global = head_idx * head_dim + c;
        proj_val += out_val * w_o[w_offset + c_global * head_dim + c];
    }

    float residual = x[(seq_idx * batch_size + batch_idx) * embed_dim + head_idx * head_dim + head_val_idx];
    out[(seq_idx * batch_size + batch_idx) * embed_dim + head_idx * head_dim + head_val_idx] = proj_val + residual;
}

__global__ void layernorm_stats_kernel(const float* x, float* mean, float* rstd, float eps, int embed_dim, int seq_len, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * batch_size;
    if (idx >= total) return;

    int batch_idx = idx / seq_len;
    int seq_idx = idx % seq_len;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int c = 0; c < embed_dim; ++c) {
        float val = x[(seq_idx * batch_size + batch_idx) * embed_dim + c];
        sum += val;
        sq_sum += val * val;
    }
    float m = sum / embed_dim;
    float var = sq_sum / embed_dim - m * m;
    float r = rsqrtf(var + eps);
    mean[(seq_idx * batch_size + batch_idx)] = m;
    rstd[(seq_idx * batch_size + batch_idx)] = r;
}

__global__ void layernorm_kernel(const float* x, float* out, float* mean, float* rstd, float eps, int embed_dim, int seq_len, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * batch_size * embed_dim;
    if (idx >= total) return;

    int batch_idx = idx / (seq_len * embed_dim);
    int rest = idx % (seq_len * embed_dim);
    int seq_idx = rest / embed_dim;
    int c = rest % embed_dim;

    float val = x[(seq_idx * batch_size + batch_idx) * embed_dim + c];
    float m = mean[(seq_idx * batch_size + batch_idx)];
    float r = rstd[(seq_idx * batch_size + batch_idx)];
    out[(seq_idx * batch_size + batch_idx) * embed_dim + c] = (val - m) * r;
}

torch::Tensor fused_mha_layernorm_cuda(
    torch::Tensor x, torch::Tensor w_q, torch::Tensor w_k, torch::Tensor w_v, torch::Tensor w_o,
    float eps) {
    
    auto seq_len = x.size(0);
    auto batch_size = x.size(1);
    auto embed_dim = x.size(2);
    auto num_heads = w_q.size(0);
    auto head_dim = embed_dim / num_heads;
    auto scale = 1.0f / sqrtf(head_dim);

    auto out = torch::zeros_like(x);
    auto mean = torch::zeros({seq_len * batch_size}, x.options());
    auto rstd = torch::zeros({seq_len * batch_size}, x.options());

    const int block_size = 256;
    const int num_blocks = (seq_len * batch_size * embed_dim + block_size - 1) / block_size;

    fused_mha_residual_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w_q.data_ptr<float>(), w_k.data_ptr<float>(), w_v.data_ptr<float>(), w_o.data_ptr<float>(),
        out.data_ptr<float>(), scale, seq_len, embed_dim, num_heads, batch_size);

    const int stats_blocks = (seq_len * batch_size + block_size - 1) / block_size;
    layernorm_stats_kernel<<<stats_blocks, block_size>>>(
        out.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(), eps, embed_dim, seq_len, batch_size);

    layernorm_kernel<<<num_blocks, block_size>>>(
        out.data_ptr<float>(), out.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(), eps, embed_dim, seq_len, batch_size);

    return out;
}

std::string fused_mha_layernorm_cpp_source = 
    "torch::Tensor fused_mha_layernorm_cuda(torch::Tensor x, torch::Tensor w_q, torch::Tensor w_k, torch::Tensor w_v, torch::Tensor w_o, float eps);";
"""

fused_mha_layernorm_lib = load_inline(
    name="fused_mha_layernorm_lib",
    cpp_sources=fused_mha_layernorm_cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_mha_layernorm_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, embed_dim, num_heads) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.fused_op = fused_mha_layernorm_lib.fused_mha_layernorm_cuda

    def forward(self, x):
        B, C, H, W = x.shape
        seq_len = H * W
        
        x = x.view(B, C, seq_len).permute(2, 0, 1)  # (seq_len, batch, embed_dim)
        
        w_q = self.q_proj.weight.view(self.num_heads, C, self.head_dim)
        w_k = self.k_proj.weight.view(self.num_heads, C, self.head_dim)
        w_v = self.v_proj.weight.view(self.num_heads, C, self.head_dim)
        w_o = self.out_proj.weight.view(self.num_heads, C, self.head_dim)
        
        out = self.fused_op(x, w_q, w_k, w_v, w_o, eps=1e-5)
        
        out = out.permute(1, 2, 0).view(B, C, H, W)
        return out

def get_inputs():
    return [torch.rand(2, 128, 128, 128)]

def get_init_inputs():
    return [128, 4]