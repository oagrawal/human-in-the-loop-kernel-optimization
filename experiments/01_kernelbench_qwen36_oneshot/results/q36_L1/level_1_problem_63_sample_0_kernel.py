import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <torch/checks.h>

__global__ void conv2d_kernel(const float* __restrict__ input, 
                              const float* __restrict__ weight, 
                              const float* __restrict__ bias, 
                              float* __restrict__ output,
                              int N, int C, int H, int W, int OC, int KH, int KW,
                              int stride, int padding, int dilation) {
    // Optimized for stride=1 and dilation=1 with shared memory tiling
    int n_oc = blockIdx.z;
    int n = n_oc / OC;
    int oc = n_oc % OC;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int out_w = (W + 2 * padding - (KW - 1) - 1) / stride + 1;
    int out_h = (H + 2 * padding - (KH - 1) - 1) / stride + 1;

    if (n >= N || y >= out_h || x >= out_w) return;

    __shared__ float tile_in[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int base_x = x - padding;
    int base_y = y - padding;

    float sum = 0.0f;
    int w_base = oc * C * KH * KW;

    for (int c = 0; c < C; ++c) {
        #pragma unroll
        for (int i = 0; i < blockDim.x + KW - 1; ++i) {
            #pragma unroll
            for (int j = 0; j < blockDim.y + KH - 1; ++j) {
                int gx = base_x + tx + i;
                int gy = base_y + ty + j;
                float val = 0.0f;
                if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
                    val = input[n * C * H * W + c * H * W + gy * W + gx];
                }
                tile_in[j][i] = val;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k_h = 0; k_h < KH; ++k_h) {
            #pragma unroll
            for (int k_w = 0; k_w < KW; ++k_w) {
                float w = weight[w_base + c * KH * KW + k_h * KW + k_w];
                sum += w * tile_in[k_h + ty][k_w + tx];
            }
        }
        __syncthreads();
    }

    if (bias != nullptr) {
        sum += bias[oc];
    }
    output[(n * OC + oc) * out_h * out_w + y * out_w + x] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation) {
    TORCH_CHECK(stride == 1 && dilation == 1, "Custom kernel optimized for stride=1, dilation=1");
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(), "Inputs must be on CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "FP32 precision required");

    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto OC = weight.size(0);
    auto KH = weight.size(2);
    auto KW = weight.size(3);

    auto out_h = (H + 2 * padding - (KH - 1) - 1) / stride + 1;
    auto out_w = (W + 2 * padding - (KW - 1) - 1) / stride + 1;

    auto output = torch::zeros({N, OC, out_h, out_w}, input.options());

    dim3 block(16, 16, 1);
    dim3 grid((out_w + 15) / 16, (out_h + 15) / 16, N * OC);

    conv2d_kernel<<<grid, block>>>(input.data_ptr<float>(), weight.data_ptr<float>(),
                                   bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
                                   output.data_ptr<float>(), N, C, H, W, OC, KH, KW,
                                   stride, padding, dilation);
    return output;
}
"""

cpp_source = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation);
"""

conv_module = load_inline(
    name="conv2d_custom",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv2d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--expt-extended-lambda"],
)


class ModelNew(nn.Module):
    """
    Performs a standard 2D convolution operation with a custom optimized CUDA kernel.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight.contiguous()
        bias = self.conv2d.bias.contiguous() if self.conv2d.bias is not None else torch.empty(0, device=x.device, dtype=torch.float32)
        
        return conv_module.conv2d_cuda(
            x, 
            weight, 
            bias, 
            self.conv2d.stride[0], 
            self.conv2d.padding[0], 
            self.conv2d.dilation[0]
        )