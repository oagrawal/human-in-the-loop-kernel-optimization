import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float cube = val * val * val;
        out[idx] = 0.5f * val * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (val + 0.044715f * cube)));
    }
}

__global__ void softmax_kernel(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x;
    if (row < rows) {
        const float* row_ptr = x + row * cols;
        float* out_ptr = out + row * cols;
        float max_val = -INFINITY;
        for (int j = 0; j < cols; ++j) if (row_ptr[j] > max_val) max_val = row_ptr[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) { out_ptr[j] = expf(row_ptr[j] - max_val); sum += out_ptr[j]; }
        for (int j = 0; j < cols; ++j) { out_ptr[j] /= sum; }
    }
}

__global__ void layer_norm_kernel(const float* x, float* out, const float* gamma, const float* beta, int rows, int cols) {
    int row = blockIdx.x;
    if (row < rows) {
        const float* row_ptr = x + row * cols;
        float* out_ptr = out + row * cols;
        float mean = 0.0f;
        for (int j = 0; j < cols; ++j) mean += row_ptr[j];
        mean /= cols;
        float var = 0.0f;
        for (int j = 0; j < cols; ++j) { float diff = row_ptr[j] - mean; var += diff * diff; }
        var = sqrtf(var / cols + 1e-5f);
        for (int j = 0; j < cols; ++j) { out_ptr[j] = (row_ptr[j] - mean) / var * gamma[j] + beta[j]; }
    }
}

__global__ void matmul_bias_kernel(const float* A, const float* B, const float* bias, float* C, int M, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        int m = idx / N;
        int n = idx % N;
        float sum = 0.0f;
        const float* a_ptr = A + m * K;
        const float* b_ptr = B + n * K;
        for (int k = 0; k < K; ++k) { sum += a_ptr[k] * b_ptr[k]; }
        C[idx] = sum + bias[n];
    }
}

torch::Tensor gelu_forward_cuda(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);
    const int block = 256;
    const int grid = (size + block - 1) / block;
    gelu_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor softmax_forward_cuda(torch::Tensor x) {
    int rows = x.numel() / x.size(-1);
    auto out = torch::empty_like(x);
    softmax_kernel<<<rows, 1>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, x.size(-1));
    return out;
}

torch::Tensor layer_norm_forward_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int cols = x.size(-1);
    int rows = x.numel() / cols;
    auto out = torch::empty_like(x);
    layer_norm_kernel<<<rows, 1>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                   weight.data_ptr<float>(), bias.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor linear_forward_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int m = x.size(0);
    int n = weight.size(0);
    int k = weight.size(1);
    auto out = torch::empty({m, n}, x.options());
    int total = m * n;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    matmul_bias_kernel<<<grid, block>>>(x.data_ptr<float>(), weight.data_ptr<float>(),
                                        bias.data_ptr<float>(), out.data_ptr<float>(), m, n, k);
    return out;
}
"""

cpp_source = """
torch::Tensor gelu_forward_cuda(torch::Tensor x);
torch::Tensor softmax_forward_cuda(torch::Tensor x);
torch::Tensor layer_norm_forward_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor linear_forward_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

vit_ops = load_inline(
    name="vit_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["gelu_forward_cuda", "softmax_forward_cuda", "layer_norm_forward_cuda", "linear_forward_cuda"],
    verbose=True,
    extra_cflags=["-std=c++14"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, dropout=0.1, emb_dropout=0.1):
        super(ModelNew, self).__init__()
        assert image_size % patch_size == 0
        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * patch_size ** 2

        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.patch_to_embedding = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.depth = depth
        self.heads = heads
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.head_dim = dim // heads

        # Transformer parameters
        self.qkv_weight = nn.Parameter(torch.randn(3 * dim, dim))
        self.qkv_bias = nn.Parameter(torch.randn(3 * dim))
        self.attn_out_weight = nn.Parameter(torch.randn(dim, dim))
        self.attn_out_bias = nn.Parameter(torch.randn(dim))
        self.ln1_weight = nn.Parameter(torch.ones(dim))
        self.ln1_bias = nn.Parameter(torch.zeros(dim))
        self.ln2_weight = nn.Parameter(torch.ones(dim))
        self.ln2_bias = nn.Parameter(torch.zeros(dim))
        self.mlp1_weight = nn.Parameter(torch.randn(mlp_dim, dim))
        self.mlp1_bias = nn.Parameter(torch.randn(mlp_dim))
        self.mlp2_weight = nn.Parameter(torch.randn(dim, mlp_dim))
        self.mlp2_bias = nn.Parameter(torch.randn(dim))

        self.to_cls_token = nn.Identity()
        self.head1_weight = nn.Parameter(torch.randn(mlp_dim, dim))
        self.head1_bias = nn.Parameter(torch.randn(mlp_dim))
        self.head2_weight = nn.Parameter(torch.randn(num_classes, mlp_dim))
        self.head2_bias = nn.Parameter(torch.randn(num_classes))

        self.vit_ops = vit_ops

    def forward(self, img):
        p = self.patch_size
        x = img.unfold(2, p, p).unfold(3, p, p).reshape(img.shape[0], -1, p*p*img.shape[1])
        x = self.patch_to_embedding(x)

        cls_tokens = self.cls_token.expand(img.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding
        x = self.dropout(x)

        B, L, D = x.shape
        x_flat = x.reshape(B * L, D)

        for _ in range(self.depth):
            # LayerNorm 1
            x_flat = self.vit_ops.layer_norm_forward_cuda(x_flat, self.ln1_weight, self.ln1_bias)

            # QKV Projections
            qkv = self.vit_ops.linear_forward_cuda(x_flat, self.qkv_weight, self.qkv_bias)
            qkv = qkv.reshape(B, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            # Attention
            attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attn = attn.reshape(B * self.heads, L * L)
            attn = self.vit_ops.softmax_forward_cuda(attn)
            attn = attn.reshape(B, self.heads, L, L)

            out = torch.matmul(attn, v)
            out = out.transpose(1, 2).reshape(B * L, D)

            # Output Projection
            out = self.vit_ops.linear_forward_cuda(out, self.attn_out_weight, self.attn_out_bias)
            x_flat = x_flat + out

            # LayerNorm 2
            x_flat = self.vit_ops.layer_norm_forward_cuda(x_flat, self.ln2_weight, self.ln2_bias)

            # MLP
            mlp = self.vit_ops.linear_forward_cuda(x_flat, self.mlp1_weight, self.mlp1_bias)
            mlp = self.vit_ops.gelu_forward_cuda(mlp)
            mlp = self.vit_ops.linear_forward_cuda(mlp, self.mlp2_weight, self.mlp2_bias)
            x_flat = x_flat + mlp

        x = x_flat.reshape(B, L, D)
        x = self.to_cls_token(x[:, 0])

        # Classification Head
        out = self.vit_ops.linear_forward_cuda(x, self.head1_weight, self.head1_bias)
        out = self.vit_ops.gelu_forward_cuda(out)
        out = self.vit_ops.linear_forward_cuda(out, self.head2_weight, self.head2_bias)
        return out