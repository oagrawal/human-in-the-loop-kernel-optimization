import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <math.h>

__global__ void fused_min_tanh_kernel(const float* x, float* out, int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * height * width;

    if (idx < total) {
        int w = idx % width;
        int h = (idx / width) % height;
        int b = idx / (height * width);

        float min_val = FLT_MAX;
        int base_offset = b * channels * height * width + h * width + w;
        int channel_stride = height * width;

        for (int c = 0; c < channels; ++c) {
            float val = x[base_offset + c * channel_stride];
            if (val < min_val) {
                min_val = val;
            }
        }

        float tanh1 = tanhf(min_val);
        float tanh2 = tanhf(tanh1);
        out[idx] = tanh2;
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 4, "Input must be a 4D tensor (NCHW)");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be FP32");

    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);

    auto out = torch::zeros({batch_size, 1, height, width}, x.options());

    const int block_size = 256;
    const int total = batch_size * height * width;
    const int num_blocks = (total + block_size - 1) / block_size;

    fused_min_tanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, channels, height, width);

    return out;
}
"""

fused_ops_cpp_source = """
torch::Tensor fused_min_tanh_cuda(torch::Tensor x);
"""

fused_ops = load_inline(
    name="fused_min_tanh",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_min_tanh_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        x = fused_ops.fused_min_tanh_cuda(x)
        return x