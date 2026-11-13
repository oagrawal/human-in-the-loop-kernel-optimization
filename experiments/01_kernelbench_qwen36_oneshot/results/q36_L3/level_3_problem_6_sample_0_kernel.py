import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

fused_inception_cuda = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

__global__ void fused_inception_kernel(
    const float* input,
    const float* w1,
    const float* w3_1, const float* w3_2,
    const float* w5_1, const float* w5_2,
    const float* w_pool,
    float* output,
    int B, int C_in, int H, int W,
    int C1, int R3, int C3, int R5, int C5, int P
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (x >= W || y >= H || b >= B) return;

    const float* inp = input + b * C_in * H * W;
    float* out = output + b * (C1 + C3 + C5 + P) * H * W;

    // Branch 1x1
    for (int c = 0; c < C1; ++c) {
        float acc = 0.0f;
        const float* wc = w1 + c * C_in;
        for (int k = 0; k < C_in; ++k) {
            acc += inp[k * H * W + y * W + x] * wc[k];
        }
        out[c * H * W + y * W + x] = acc;
    }

    // Branch 3x3
    int off3 = C1;
    for (int c = 0; c < C3; ++c) {
        float acc = 0.0f;
        const float* wc = w3_2 + c * R3 * 9;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int ny = y + dy;
                int nx = x + dx;
                if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;

                for (int r = 0; r < R3; ++r) {
                    float red = 0.0f;
                    const float* wr = w3_1 + r * C_in;
                    const float* in_ptr = inp + r * H * W + ny * W + nx;
                    for (int k = 0; k < C_in; ++k) {
                        red += in_ptr[k * H * W] * wr[k];
                    }
                    int w_idx = ((dy + 1) * 3 + (dx + 1)) * R3 + r;
                    acc += red * wc[w_idx];
                }
            }
        }
        out[(off3 + c) * H * W + y * W + x] = acc;
    }

    // Branch 5x5
    int off5 = C1 + C3;
    for (int c = 0; c < C5; ++c) {
        float acc = 0.0f;
        const float* wc = w5_2 + c * R5 * 25;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int ny = y + dy;
                int nx = x + dx;
                if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;

                for (int r = 0; r < R5; ++r) {
                    float red = 0.0f;
                    const float* wr = w5_1 + r * C_in;
                    const float* in_ptr = inp + r * H * W + ny * W + nx;
                    for (int k = 0; k < C_in; ++k) {
                        red += in_ptr[k * H * W] * wr[k];
                    }
                    int w_idx = ((dy + 2) * 5 + (dx + 2)) * R5 + r;
                    acc += red * wc[w_idx];
                }
            }
        }
        out[(off5 + c) * H * W + y * W + x] = acc;
    }

    // Branch Pool
    int offp = C1 + C3 + C5;
    for (int c = 0; c < P; ++c) {
        float acc = 0.0f;
        const float* wc = w_pool + c * C_in;
        for (int k = 0; k < C_in; ++k) {
            float max_val = -1e9f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int ny = y + dy;
                    int nx = x + dx;
                    if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
                    float val = inp[k * H * W + ny * W + nx];
                    if (val > max_val) max_val = val;
                }
            }
            acc += max_val * wc[k];
        }
        out[(offp + c) * H * W + y * W + x] = acc;
    }
}

torch::Tensor fused_inception_forward(torch::Tensor input, torch::Tensor w1, torch::Tensor w3_1, torch::Tensor w3_2, torch::Tensor w5_1, torch::Tensor w5_2, torch::Tensor w_pool, int C1, int R3, int C3, int R5, int C5, int P) {
    auto B = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = C1 + C3 + C5 + P;

    auto output = torch::zeros({B, C_out, H, W}, input.options());

    dim3 block(16, 16);
    dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y, B);

    fused_inception_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        w1.data_ptr<float>(),
        w3_1.data_ptr<float>(), w3_2.data_ptr<float>(),
        w5_1.data_ptr<float>(), w5_2.data_ptr<float>(),
        w_pool.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H, W,
        C1, R3, C3, R5, C5, P
    );

    return output;
}
"""

fused_inception_cpp = (
    "torch::Tensor fused_inception_forward(torch::Tensor input, torch::Tensor w1, torch::Tensor w3_1, torch::Tensor w3_2, torch::Tensor w5_1, torch::Tensor w5_2, torch::Tensor w_pool, int C1, int R3, int C3, int R5, int C5, int P);"
)

fused_inception = load_inline(
    name="fused_inception",
    cpp_sources=fused_inception_cpp,
    cuda_sources=fused_inception_cuda,
    functions=["fused_inception_forward"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super(ModelNew, self).__init__()
        
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1, bias=False)
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1, bias=False),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1, bias=False)
        )
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1, bias=False),
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2, bias=False)
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1, bias=False)
        )
        
        self.in_channels = in_channels
        self.out_1x1 = out_1x1
        self.reduce_3x3 = reduce_3x3
        self.out_3x3 = out_3x3
        self.reduce_5x5 = reduce_5x5
        self.out_5x5 = out_5x5
        self.pool_proj = pool_proj
    
    def forward(self, x):
        return fused_inception.fused_inception_forward(
            x,
            self.branch1x1.weight,
            self.branch3x3[0].weight,
            self.branch3x3[1].weight,
            self.branch5x5[0].weight,
            self.branch5x5[1].weight,
            self.branch_pool[1].weight,
            self.out_1x1,
            self.reduce_3x3,
            self.out_3x3,
            self.reduce_5x5,
            self.out_5x5,
            self.pool_proj
        )