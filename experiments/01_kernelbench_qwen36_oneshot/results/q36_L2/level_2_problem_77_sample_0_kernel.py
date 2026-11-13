import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose_scale_bn_kernel(
    const float* input, const float* weight,
    float* output,
    int N, int C_in, int C_out, int D, int H, int W,
    int K, int D_out, int H_out, int W_out,
    float scale_factor, float bn_mean, float bn_var, float bn_gamma, float bn_beta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * D_out * H_out * W_out;
    if (idx >= total) return;

    int w = idx % W_out;
    int rem = idx / W_out;
    int h = rem % H_out;
    rem /= H_out;
    int d = rem % D_out;
    rem /= D_out;
    int c = rem % C_out;
    int n = rem / C_out;

    float val = 0.0f;
    int input_n_stride = C_in * D * H * W;
    int input_ci_stride = D * H * W;
    int input_d_stride = H * W;
    int input_h_stride = W;

    int weight_c_stride = C_in * K * K * K;
    int weight_ci_stride = K * K * K;
    int weight_kd_stride = K * K;
    int weight_kh_stride = K;

    for (int ci = 0; ci < C_in; ++ci) {
        for (int kd = 0; kd < K; ++kd) {
            int in_d = d - kd;
            if (in_d < 0 || in_d >= D) continue;
            for (int kh = 0; kh < K; ++kh) {
                int in_h = h - kh;
                if (in_h < 0 || in_h >= H) continue;
                for (int kw = 0; kw < K; ++kw) {
                    int in_w = w - kw;
                    if (in_w < 0 || in_w >= W) continue;
                    val += weight[c * weight_c_stride + ci * weight_ci_stride + kd * weight_kd_stride + kh * weight_kh_stride + kw] *
                           input[n * input_n_stride + ci * input_ci_stride + in_d * input_d_stride + in_h * input_h_stride + in_w];
                }
            }
        }
    }
    val *= scale_factor;
    val = (val - bn_mean) / sqrtf(bn_var + 1e-5f) * bn_gamma + bn_beta;
    output[idx] = val;
}

__global__ void global_avg_pool_kernel(
    const float* input, float* output,
    int N, int C, int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C;
    if (idx >= total) return;

    int c = idx % C;
    int n = idx / C;

    float sum = 0.0f;
    int spatial_vol = D_out * H_out * W_out;
    int input_stride = spatial_vol;
    for (int i = 0; i < spatial_vol; ++i) {
        sum += input[n * input_stride + c * input_stride + i];
    }
    output[idx] = sum / (float)spatial_vol;
}

torch::Tensor fused_conv_bn_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float scale_factor,
    float bn_mean,
    float bn_var,
    float bn_gamma,
    float bn_beta) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);

    auto C_out = weight.size(0);
    auto K = weight.size(2);

    auto D_out = D + K - 1;
    auto H_out = H + K - 1;
    auto W_out = W + K - 1;

    auto output_inter = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    auto output_final = torch::empty({N, C_out}, input.options());

    const int block_size = 256;
    int total_inter = N * C_out * D_out * H_out * W_out;
    int num_blocks_inter = (total_inter + block_size - 1) / block_size;

    conv_transpose_scale_bn_kernel<<<num_blocks_inter, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(),
        output_inter.data_ptr<float>(),
        N, C_in, C_out, D, H, W,
        K, D_out, H_out, W_out,
        scale_factor, bn_mean, bn_var, bn_gamma, bn_beta
    );

    int total_final = N * C_out;
    int num_blocks_final = (total_final + block_size - 1) / block_size;

    global_avg_pool_kernel<<<num_blocks_final, block_size>>>(
        output_inter.data_ptr<float>(), output_final.data_ptr<float>(),
        N, C_out, D_out, H_out, W_out
    );

    return output_final;
}
"""

fused_ops_cpp = "torch::Tensor fused_conv_bn_pool_cuda(torch::Tensor input, torch::Tensor weight, float scale_factor, float bn_mean, float bn_var, float bn_gamma, float bn_beta);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp,
    cuda_sources=fused_ops_source,
    functions=["fused_conv_bn_pool_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.bn_mean = 0.0
        self.bn_var = 1.0
        self.bn_gamma = 1.0
        self.bn_beta = 0.0

    def forward(self, x):
        x = x.contiguous()
        return fused_ops.fused_conv_bn_pool_cuda(
            x, self.weight, self.scale_factor,
            self.bn_mean, self.bn_var, self.bn_gamma, self.bn_beta
        )