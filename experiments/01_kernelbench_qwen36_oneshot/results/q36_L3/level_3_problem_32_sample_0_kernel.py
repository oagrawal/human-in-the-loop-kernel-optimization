import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define THREADS 256

__global__ void fused_transformer_layer_kernel(
    const float* __restrict__ x, float* __restrict__ out,
    const float* __restrict__ w1, const float* __restrict__ b1,
    const float* __restrict__ w2, const float* __restrict__ b2,
    const float* __restrict__ ln1_w, const float* __restrict__ ln1_b,
    const float* __restrict__ ln2_w, const float* __restrict__ ln2_b,
    const float* __restrict__ qkv_w, const float* __restrict__ qkv_b,
    const float* __restrict__ out_w, const float* __restrict__ out_b,
    int B, int N, int D, int D_ff) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_tokens = B * N;
    if (idx >= total_tokens) return;
    
    const float* x_ptr = x + idx * D;
    float* out_ptr = out + idx * D;
    
    // LayerNorm1
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < D; ++i) mean += x_ptr[i];
    mean /= D;
    for (int i = 0; i < D; ++i) var += (x_ptr[i] - mean) * (x_ptr[i] - mean);
    var = sqrtf(var / D + 1e-5f);
    
    float ln1_x[512]; 
    for (int i = 0; i < D; ++i) {
        ln1_x[i] = (x_ptr[i] - mean) / var * ln1_w[i] + ln1_b[i];
    }
    
    // QKV Projection
    float q[512], k[512], v[512];
    for (int i = 0; i < D; ++i) {
        q[i] = k[i] = v[i] = 0.0f;
        for (int j = 0; j < D; ++j) {
            q[i] += ln1_x[j] * qkv_w[j * 3 * D + i];
            k[i] += ln1_x[j] * qkv_w[j * 3 * D + D + i];
            v[i] += ln1_x[j] * qkv_w[j * 3 * D + 2 * D + i];
        }
        q[i] += qkv_b[i];
        k[i] += qkv_b[D + i];
        v[i] += qkv_b[2 * D + i];
    }
    
    // Attention
    float scores[64]; 
    float attn_out[512] = {0.0f};
    float max_score = -1e9f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int k_dim = 0; k_dim < D; ++k_dim) {
            score += q[k_dim] * k[j * D + k_dim];
        }
        score /= sqrtf(D);
        scores[j] = score;
        if (score > max_score) max_score = score;
    }
    float sum_exp = 0.0f;
    for (int j = 0; j < N; ++j) {
        scores[j] = expf(scores[j] - max_score);
        sum_exp += scores[j];
    }
    for (int j = 0; j < N; ++j) scores[j] /= sum_exp;
    
    for (int j = 0; j < N; ++j) {
        float factor = scores[j];
        for (int k_dim = 0; k_dim < D; ++k_dim) {
            attn_out[k_dim] += factor * v[j * D + k_dim];
        }
    }
    
    // Output Projection
    float attn_proj[512];
    for (int i = 0; i < D; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < D; ++j) {
            sum += attn_out[j] * out_w[j * D + i];
        }
        attn_proj[i] = sum + out_b[i];
    }
    
    // Residual Add 1
    float x_attn[512];
    for (int i = 0; i < D; ++i) x_attn[i] = ln1_x[i] + attn_proj[i];
    
    // LayerNorm2
    mean = 0.0f; var = 0.0f;
    for (int i = 0; i < D; ++i) mean += x_attn[i];
    mean /= D;
    for (int i = 0; i < D; ++i) var += (x_attn[i] - mean) * (x_attn[i] - mean);
    var = sqrtf(var / D + 1e-5f);
    
    float ln2_x[512];
    for (int i = 0; i < D; ++i) {
        ln2_x[i] = (x_attn[i] - mean) / var * ln2_w[i] + ln2_b[i];
    }
    
    // MLP
    float mlp_hidden[2048]; 
    for (int i = 0; i < D_ff; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < D; ++j) {
            sum += ln2_x[j] * w1[j * D_ff + i];
        }
        sum += b1[i];
        mlp_hidden[i] = fmaxf(0.0f, sum);
    }
    
    float mlp_out[512];
    for (int i = 0; i < D; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < D_ff; ++j) {
            sum += mlp_hidden[j] * w2[j * D + i];
        }
        sum += b2[i];
        mlp_out[i] = sum;
    }
    
    // Residual Add 2
    for (int i = 0; i < D; ++i) {
        out_ptr[i] = x_ptr[i] + mlp_out[i];
    }
}

torch::Tensor fused_transformer_layer_cuda(
    torch::Tensor x,
    torch::Tensor w1, torch::Tensor b1,
    torch::Tensor w2, torch::Tensor b2,
    torch::Tensor ln1_w, torch::Tensor ln1_b,
    torch::Tensor ln2_w, torch::Tensor ln2_b,
    torch::Tensor qkv_w, torch::Tensor qkv_b,
    torch::Tensor out_w, torch::Tensor out_b,
    int64_t D_ff) {
    
    auto B = x.size(0);
    auto N = x.size(1);
    auto D = x.size(2);
    
    auto out = torch::empty_like(x);
    
    const int block_size = 256;
    const int num_blocks = (B * N + block_size - 1) / block_size;
    
    fused_transformer_layer_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), b2.data_ptr<float>(),
        ln1_w.data_ptr<float>(), ln1_b.data_ptr<float>(),
        ln2_w.data_ptr<float>(), ln2_b.data_ptr<float>(),
        qkv_w.data_ptr<float>(), qkv_b.data_ptr<float>(),
        out_w.data_ptr<float>(), out_b.data_ptr<float>(),
        B, N, D, (int)D_ff
    );
    
    return out;
}
"""

cpp_source = (
    "torch::Tensor fused_transformer_layer_cuda("
    "torch::Tensor x, torch::Tensor w1, torch::Tensor b1, "
    "torch::Tensor w2, torch::Tensor b2, torch::Tensor ln1_w, torch::Tensor ln1_b, "
    "torch::Tensor ln2_w, torch::Tensor ln2_b, torch::Tensor qkv_w, torch::Tensor qkv_b, "
    "torch::Tensor out_w, torch::Tensor out_b, int64_t D_ff);"
)

fused_transformer = load_inline(
    name="fused_transformer",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_transformer_layer_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class FusedTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        
        self.ln1_w = nn.Parameter(torch.ones(d_model))
        self.ln1_b = nn.Parameter(torch.zeros(d_model))
        self.ln2_w = nn.Parameter(torch.ones(d_model))
        self.ln2_b = nn.Parameter(torch.zeros(d_model))
        
        self.qkv_w = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.qkv_b = nn.Parameter(torch.zeros(3 * d_model))
        self.out_w = nn.Parameter(torch.empty(d_model, d_model))
        self.out_b = nn.Parameter(torch.zeros(d_model))
        
        self.w1 = nn.Parameter(torch.empty(d_model, dim_feedforward))
        self.b1 = nn.Parameter(torch.zeros(dim_feedforward))
        self.w2 = nn.Parameter(torch.empty(dim_feedforward, d_model))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.qkv_w, a=0, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.qkv_b)
        nn.init.kaiming_uniform_(self.out_w, a=0, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.out_b)
        nn.init.kaiming_uniform_(self.w1, a=0, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.b1)
        nn.init.kaiming_uniform_(self.w2, a=0, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.b2)
        
    def forward(self, x):
        return fused_transformer.fused_transformer_layer_cuda(
            x, self.w1, self.b1, self.w2, self.b2,
            self.ln1_w, self.ln1_b, self.ln2_w, self.ln2_b,
            self.qkv_w, self.qkv_b, self.out_w, self.out_b,
            self.dim_feedforward
        )


class ModelNew(nn.Module):
    def __init__(self, num_classes, embed_dim=512, num_heads=8, num_layers=6, 
                 mlp_ratio=4.0, patch_size=4, in_channels=3, image_size=32):
        super(ModelNew, self).__init__()

        self.patch_size = patch_size
        self.image_size = image_size
        self.embed_dim = embed_dim

        self.conv1 = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.linear_proj = nn.Linear(embed_dim * num_patches, embed_dim)

        self.transformer_layers = nn.ModuleList([
            FusedTransformerLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=0.0,
            ) for _ in range(num_layers)
        ])

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.fc_out = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.conv1(x)
        x = x.flatten(start_dim=1)
        x = self.linear_proj(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x.unsqueeze(1)), dim=1)

        for layer in self.transformer_layers:
            x = layer(x)

        return self.fc_out(x[:, 0])