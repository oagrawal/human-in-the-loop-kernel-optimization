import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv_transpose1d_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose1d_kernel(
    const float* x,
    const float* w,
    float* y,
    const float* bias,
    int N,
    int C_in,
    int C_out,
    int L_in,
    int L_out,
    int K,
    int D,
    int S,
    int P
) {
    int batch_idx = blockIdx.z;
    int c_out_idx = blockIdx.y;
    int l_start = blockIdx.x * blockDim.x;
    
    int tid = threadIdx.x;
    int l_idx = l_start + tid;
    
    if (l_idx >= L_out) return;
    
    int window_len = blockDim.x + (K - 1) * D;
    
    extern __shared__ float smem[];
    float* smem_x = smem;
    float* smem_w = smem_x + C_in * window_len;
    
    // Load x into shared memory
    for (int c = 0; c < C_in; c++) {
        for (int i = tid; i < window_len; i += blockDim.x) {
            int l_global = l_start - (K - 1) * D + i + P;
            float val = 0.0f;
            if (l_global >= 0 && l_global < L_in) {
                val = x[batch_idx * C_in * L_in + c * L_in + l_global];
            }
            smem_x[c * window_len + i] = val;
        }
    }
    
    __syncthreads();
    
    // Load w row into shared memory
    for (int c = 0; c < C_in; c++) {
        for (int k = tid; k < K; k += blockDim.x) {
            smem_w[c * K + k] = w[c_out_idx * C_in * K + c * K + k];
        }
    }
    
    __syncthreads();
    
    float sum = 0.0f;
    int base = tid + (K - 1) * D;
    
    for (int c = 0; c < C_in; c++) {
        for (int k = 0; k < K; k++) {
            int idx = base - k * D;
            sum += smem_x[c * window_len + idx] * smem_w[c * K + k];
        }
    }
    
    if (bias) {
        sum += bias[c_out_idx];
    }
    
    y[batch_idx * C_out * L_out + c_out_idx * L_out + l_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto L_in = x.size(2);
    auto C_out = w.size(0);
    auto K = w.size(2);
    
    auto L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;
    
    auto y = torch::zeros({N, C_out, L_out}, x.options());
    
    int block_size = 64;
    int grid_x = (L_out + block_size - 1) / block_size;
    dim3 grid(grid_x, C_out, N);
    dim3 block(block_size);
    
    int window_len = block_size + (K - 1) * dilation;
    int shared_mem_size = C_in * (window_len + K) * sizeof(float);
    
    const float* bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;
    
    conv_transpose1d_kernel<<<grid, block, shared_mem_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        y.data_ptr<float>(),
        bias_ptr,
        N, C_in, C_out, L_in, L_out, K, dilation, stride, padding
    );
    
    return y;
}
"""

conv_transpose1d_cpp_source = (
    "torch::Tensor conv_transpose1d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias, int stride, int padding, int dilation);"
)

conv_transpose1d = load_inline(
    name="conv_transpose1d",
    cpp_sources=conv_transpose1d_cpp_source,
    cuda_sources=conv_transpose1d_source,
    functions=["conv_transpose1d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias,
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )