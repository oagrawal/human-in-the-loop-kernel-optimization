import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ unsigned long long xorshift64(unsigned long long &state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

__global__ void fuse_min_clamp_dropout_kernel(
    const float* input,
    float* output,
    int n,
    float min_val,
    float max_val,
    float p,
    unsigned long long seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = input[idx];
        
        // Fused min and clamp operations
        if (val < min_val) val = min_val;
        if (val > max_val) val = max_val;

        // Fused dropout (inverse scaling)
        if (p > 0.0f) {
            unsigned long long rng_state = seed + idx;
            unsigned long long r = xorshift64(rng_state);
            float rand_val = (float)(r & 0x7FFFFFFF) / 2147483647.0f;
            if (rand_val < p) {
                val = 0.0f;
            } else {
                val *= (1.0f / (1.0f - p));
            }
        }
        output[idx] = val;
    }
}

torch::Tensor fuse_min_clamp_dropout_cuda(torch::Tensor input, float min_val, float max_val, float p, unsigned long long seed) {
    auto output = torch::empty_like(input);
    int n = input.numel();
    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    fuse_min_clamp_dropout_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), n, min_val, max_val, p, seed);
    return output;
}
"""

fused_cpp_source = "torch::Tensor fuse_min_clamp_dropout_cuda(torch::Tensor, float, float, float, unsigned long long);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fuse_min_clamp_dropout_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.min_value = min_value
        self.max_value = max_value
        self.dropout_p = dropout_p

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        # Fused kernel replaces torch.min, torch.clamp, and nn.Dropout in a single pass
        seed = 42
        x = fused_ops.fuse_min_clamp_dropout_cuda(x, self.min_value, self.max_value, self.dropout_p, seed)
        return x