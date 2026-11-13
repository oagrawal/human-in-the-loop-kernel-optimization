import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* x, float* out, int B, int C, int H, int W, int pool_k) {
    float inv_count = 1.0f / (pool_k * pool_k);
    
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += blockDim.x * gridDim.x) {
        float sum = 0.0f;
        int pool_h = H / pool_k;
        int pool_w = W / pool_k;
        int stride_c = H * W;
        
        for (int c = 0; c < C; ++c) {
            for (int ph = 0; ph < pool_h; ++ph) {
                for (int pw = 0; pw < pool_w; ++pw) {
                    float avg = 0.0f;
                    int base_idx = b * C * H * W + c * stride_c + ph * pool_k * W;
                    for (int kh = 0; kh < pool_k; ++kh) {
                        for (int kw = 0; kw < pool_k; ++kw) {
                            avg += x[base_idx + kh * W + pw * pool_k + kw];
                        }
                    }
                    avg *= inv_count;
                    float sig = 1.0f / (1.0f + expf(-avg));
                    sum += sig;
                }
            }
        }
        out[b] = sum;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, int pool_k) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 4, "x must be 4D");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be FP32");
    
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::zeros({B}, x.options());

    const int block_size = 256;
    const int num_blocks = (B + block_size - 1) / block_size;

    fused_ops_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W, pool_k);

    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_ops_cuda(torch::Tensor x, int pool_k);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_ops_cuda(x, self.pool_kernel_size)
        return x