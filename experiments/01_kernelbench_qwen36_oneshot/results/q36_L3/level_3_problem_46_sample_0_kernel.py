import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

vlade_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vlade_kernel(const float* logits, const float* clusters2, const float* x,
                             float* out, int B, int N, int D, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * K * D;
    if (idx >= total) return;

    int b = idx / (K * D);
    int rem = idx % (K * D);
    int k = rem / D;
    int d = rem % D;

    float sum_assign = 0.0f;
    float sum_vlad = 0.0f;

    for (int n = 0; n < N; ++n) {
        float assign = logits[b * N * K + n * K + k];
        sum_assign += assign;
        sum_vlad += assign * x[b * N * D + n * D + d];
    }

    float a_val = sum_assign * clusters2[d * K + k];
    out[idx] = sum_vlad - a_val;
}

torch::Tensor vlade_cuda(torch::Tensor logits, torch::Tensor clusters2, torch::Tensor x) {
    int B = logits.size(0);
    int N = logits.size(1);
    int K = logits.size(2);
    int D = x.size(2);

    auto out = torch::empty({B, K, D}, logits.options());
    const int block_size = 256;
    const int total = B * K * D;
    const int num_blocks = (total + block_size - 1) / block_size;

    vlade_kernel<<<num_blocks, block_size>>>(
        logits.data_ptr<float>(), clusters2.data_ptr<float>(), x.data_ptr<float>(),
        out.data_ptr<float>(), B, N, D, K
    );
    return out;
}
"""

vlade_cpp_source = "torch::Tensor vlade_cuda(torch::Tensor logits, torch::Tensor clusters2, torch::Tensor x);"

vlade_module = load_inline(
    name="vlade_cuda",
    cpp_sources=vlade_cpp_source,
    cuda_sources=vlade_cuda_source,
    functions=["vlade_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O2"],
    extra_ldflags=[""]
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

        if x_flat.device != self.clusters.device:
            raise ValueError(f"x.device {x_flat.device} != cluster.device {self.clusters.device}")

        assignment = torch.matmul(x_flat, self.clusters)
        assignment = self.batch_norm(assignment)
        assignment = F.softmax(assignment, dim=1)
        assignment = assignment[:, :self.cluster_size]
        assignment = assignment.view(-1, max_sample, self.cluster_size)

        # Ensure contiguous layout for efficient kernel access
        assignment = assignment.contiguous()
        x = x.contiguous()
        clusters2 = self.clusters2.contiguous()

        # Fused aggregation kernel replaces sum, broadcast, matmul, and subtraction
        vlad = vlade_module.vlade_cuda(assignment, clusters2, x)

        # L2 intra norm
        vlad = F.normalize(vlad, dim=-1)

        # flattening + L2 norm
        vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)
        vlad = F.normalize(vlad, dim=-1)
        return vlad