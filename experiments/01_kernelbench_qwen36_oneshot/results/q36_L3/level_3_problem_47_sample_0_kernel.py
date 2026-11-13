import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

vlad_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void vlad_aggregate_kernel(const float* assignment, const float* x, const float* a, float* out,
                                      int B, int N, int K, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K * D;
    if (idx >= total) return;

    int b = idx / (K * D);
    int rem = idx % (K * D);
    int k = rem / D;
    int d = rem % D;

    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        acc += assignment[b * N * K + n * K + k] * x[b * N * D + n * D + d];
    }
    out[idx] = acc - a[b * K * D + k * D + d];
}

__global__ void vlad_l2_norm_kernel(const float* in, float* out, int B, int K, int D) {
    int b = blockIdx.x;
    if (b >= B) return;

    int tid = threadIdx.x;
    int total = K * D;
    float sq_sum = 0.0f;
    int idx = tid;
    while (idx < total) {
        sq_sum += in[b * total + idx] * in[b * total + idx];
        idx += blockDim.x;
    }

    __shared__ float s_sum[1024];
    s_sum[tid] = sq_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float norm = sqrtf(s_sum[0]) + 1e-8f;
        float inv_norm = 1.0f / norm;
        idx = threadIdx.x;
        while (idx < total) {
            out[b * total + idx] = in[b * total + idx] * inv_norm;
            idx += blockDim.x;
        }
    }
}

torch::Tensor vlad_aggregate_cuda(torch::Tensor assignment, torch::Tensor x, torch::Tensor a) {
    auto B = assignment.size(0);
    auto N = assignment.size(1);
    auto K = assignment.size(2);
    auto D = x.size(2);

    auto out = torch::empty({B, K * D}, assignment.options());

    const int block_size = 256;
    int total = B * K * D;
    int num_blocks = (total + block_size - 1) / block_size;

    vlad_aggregate_kernel<<<num_blocks, block_size>>>(
        assignment.data_ptr<float>(), x.data_ptr<float>(), a.data_ptr<float>(), out.data_ptr<float>(),
        B, N, K, D
    );
    return out;
}

torch::Tensor vlad_l2_norm_cuda(torch::Tensor in) {
    auto B = in.size(0);
    auto K = in.size(1);
    auto D = in.size(2);

    auto out = torch::empty_like(in);

    const int block_size = 1024;
    vlad_l2_norm_kernel<<<B, block_size>>>(
        in.data_ptr<float>(), out.data_ptr<float>(), B, K, D
    );
    return out;
}
"""

vlad_cpp_source = (
    "torch::Tensor vlad_aggregate_cuda(torch::Tensor assignment, torch::Tensor x, torch::Tensor a);"
    "torch::Tensor vlad_l2_norm_cuda(torch::Tensor in);"
)

vlad_module = load_inline(
    name="vlad_cuda",
    cpp_sources=vlad_cpp_source,
    cuda_sources=vlad_cuda_source,
    functions=["vlad_aggregate_cuda", "vlad_l2_norm_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O2"],
)


class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super(ModelNew, self).__init__()

        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters

        init_sc = (1 / math.sqrt(feature_size))
        clusters = cluster_size + ghost_clusters

        self.clusters = nn.Parameter(init_sc * torch.randn(feature_size, clusters))
        self.batch_norm = nn.BatchNorm1d(clusters)
        self.clusters2 = nn.Parameter(init_sc * torch.randn(1, feature_size, cluster_size))
        self.out_dim = self.cluster_size * feature_size

    def forward(self, x, mask=None):
        max_sample = x.size()[1]
        x_flat = x.view(-1, self.feature_size)

        # Assignment computation (kept as optimized PyTorch ops)
        assignment = torch.matmul(x_flat, self.clusters)
        assignment = self.batch_norm(assignment)
        assignment = F.softmax(assignment, dim=1)
        assignment = assignment[:, :self.cluster_size]
        assignment = assignment.view(-1, max_sample, self.cluster_size)

        # Compute 'a' (mean assignment weighted by visual words)
        a_sum = torch.sum(assignment, dim=1, keepdim=True)
        a = a_sum * self.clusters2  # B x D x K
        a = a.transpose(1, 2).contiguous()  # B x K x D

        # Custom fused aggregation and L2 normalization
        vlad = vlad_module.vlad_aggregate_cuda(assignment.contiguous(), x.contiguous(), a)
        vlad = vlad_module.vlad_l2_norm_cuda(vlad)

        # Final flattening and L2 normalization
        vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)
        vlad = F.normalize(vlad)
        return vlad