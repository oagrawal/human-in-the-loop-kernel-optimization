import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

maxpool2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <algorithm>

#define TILE_H_OUT 16
#define TILE_W_OUT 16

__global__ void maxpool2d_kernel(const float* x, float* out, int N, int C, int H, int W, int H_out, int W_out, int kernel_size, int stride, int padding, int dilation) {
    int n_c = blockIdx.x;
    int h_tile = blockIdx.y;
    int w_tile = blockIdx.z;
    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int n = n_c / C;
    int c = n_c % C;

    int TILE_H = TILE_H_OUT + kernel_size - 1;
    int TILE_W = TILE_W_OUT + kernel_size - 1;

    int h_out = h_tile * TILE_H_OUT + ty;
    int w_out = w_tile * TILE_W_OUT + tx;

    if (h_out >= H_out || w_out >= W_out) {
        return;
    }

    int h_start = h_tile * TILE_H_OUT - padding;
    int w_start = w_tile * TILE_W_OUT - padding;

    extern __shared__ float smem[];
    int width = TILE_W + kernel_size - 1;
    int height = TILE_H + kernel_size - 1;

    int h_x = h_start + ty;
    int w_x = w_start + tx;

    if (h_x >= 0 && h_x < H && w_x >= 0 && w_x < W) {
        int idx = n * C * H * W + c * H * W + h_x * W + w_x;
        smem[ty * width + tx] = x[idx];
    } else {
        smem[ty * width + tx] = 0.0f;
    }

    __syncthreads();

    int h_in = h_out - padding;
    int w_in = w_out - padding;

    float max_val = -1e30f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int ih = h_in + kh * dilation;
            int iw = w_in + kw * dilation;
            int sh_ih = ty + kh * dilation;
            int sh_iw = tx + kw * dilation;
            
            // Check bounds for smem access just in case, though logic should hold
            if (sh_ih < height && sh_iw < width) {
                float val = smem[sh_ih * width + sh_iw];
                if (val > max_val) {
                    max_val = val;
                }
            }
        }
    }

    int out_idx = n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;
    out[out_idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    auto W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto out = torch::zeros({N, C, H_out, W_out}, x.options());

    const int TILE_H_OUT = 16;
    const int TILE_W_OUT = 16;
    const int TILE_H = TILE_H_OUT + kernel_size - 1;
    const int TILE_W = TILE_W_OUT + kernel_size - 1;

    const dim3 block(TILE_W, TILE_H, 1);
    const dim3 grid(N * C, (H_out + TILE_H_OUT - 1) / TILE_H_OUT, (W_out + TILE_W_OUT - 1) / TILE_W_OUT);

    const size_t shared_mem_size = (TILE_H + kernel_size - 1) * (TILE_W + kernel_size - 1) * sizeof(float);

    maxpool2d_kernel<<<grid, block, shared_mem_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W, H_out, W_out, kernel_size, stride, padding, dilation);

    return out;
}
"""

maxpool2d_cpp_source = (
    "torch::Tensor maxpool2d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation);"
)

maxpool2d = load_inline(
    name="maxpool2d",
    cpp_sources=maxpool2d_cpp_source,
    cuda_sources=maxpool2d_source,
    functions=["maxpool2d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool2d.maxpool2d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)