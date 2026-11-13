import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

triplet_loss_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void triplet_margin_loss_kernel(
    const float* anchor,
    const float* positive,
    const float* negative,
    float* out,
    int64_t batch_size,
    int64_t dim,
    float margin)
{
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum_sq_ap = 0.0f;
        float sum_sq_an = 0.0f;
        const float* a_ptr = anchor + idx * dim;
        const float* p_ptr = positive + idx * dim;
        const float* n_ptr = negative + idx * dim;

        for (int64_t j = 0; j < dim; ++j) {
            float diff_ap = a_ptr[j] - p_ptr[j];
            sum_sq_ap += diff_ap * diff_ap;
            float diff_an = a_ptr[j] - n_ptr[j];
            sum_sq_an += diff_an * diff_an;
        }

        float loss = sum_sq_ap - sum_sq_an + margin;
        if (loss < 0.0f) loss = 0.0f;

        atomicAdd(out, loss);
    }
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    anchor = anchor.contiguous();
    positive = positive.contiguous();
    negative = negative.contiguous();

    auto batch_size = anchor.size(0);
    auto dim = anchor.size(1);
    auto out = torch::zeros({}, anchor.options());

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    triplet_margin_loss_kernel<<<num_blocks, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        dim,
        margin
    );

    cudaDeviceSynchronize();
    float sum_loss = out.data_ptr<float>()[0];
    out.fill_(sum_loss / batch_size);
    return out;
}
"""

triplet_loss_cpp_source = (
    "torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);"
)

triplet_loss = load_inline(
    name="triplet_margin_loss",
    cpp_sources=triplet_loss_cpp_source,
    cuda_sources=triplet_loss_source,
    functions=["triplet_margin_loss_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0) -> None:
        super().__init__()
        self.margin = margin
        self.triplet_loss = triplet_loss

    def forward(self, anchor, positive, negative):
        return self.triplet_loss.triplet_margin_loss_cuda(anchor, positive, negative, self.margin)