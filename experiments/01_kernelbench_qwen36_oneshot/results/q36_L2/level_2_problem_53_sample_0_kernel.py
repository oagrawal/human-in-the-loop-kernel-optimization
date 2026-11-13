import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#define _USE_MATH_DEFINES
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void scale_hardtanh_gelu_kernel(const float* input, float* output, int size, float scale, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx] * scale;
        val = fmaxf(min_val, fminf(max_val, val));
        float gelu_val = 0.5f * val * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (val + 0.044715f * val * val * val)));
        output[idx] = gelu_val;
    }
}

torch::Tensor scale_hardtanh_gelu_cuda(torch::Tensor input, float scale, float min_val, float max_val) {
    auto size = input.numel();
    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    scale_hardtanh_gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, scale, min_val, max_val);
    return output;
}
"""

cpp_source = "torch::Tensor scale_hardtanh_gelu_cuda(torch::Tensor input, float scale, float min_val, float max_val);"

scale_hardtanh_gelu = load_inline(
    name="scale_hardtanh_gelu",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["scale_hardtanh_gelu_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=True)
        self.scale_hardtanh_gelu = scale_hardtanh_gelu
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def forward(self, x):
        x = self.gemm(x)
        x = self.scale_hardtanh_gelu.scale_hardtanh_gelu_cuda(x, self.scaling_factor, self.hardtanh_min, self.hardtanh_max)
        return x