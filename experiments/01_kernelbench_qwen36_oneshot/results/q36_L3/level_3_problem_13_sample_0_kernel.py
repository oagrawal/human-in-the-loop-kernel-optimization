import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused BatchNorm2d + ReLU + Conv2d + AvgPool2d
cuda_code = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_bn_relu_conv_avgpool_kernel(
    const float* x,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* conv_weight,
    float* y,
    int N,
    int C_in,
    int C_out,
    int H,
    int W,
    float eps)
{
    int n = blockIdx.x;
    int h_prime = blockIdx.y;
    int w_prime = blockIdx.z;
    int tid = threadIdx.x;

    if (n >= N || h_prime >= H/2 || w_prime >= W/2 || tid >= C_in) {
        return;
    }

    int h_base = h_prime * 2;
    int w_base = w_prime * 2;
    int x_stride_c = H * W;
    int y_stride_c = (H/2) * (W/2);

    // Use a fixed size array for accumulation. 
    // Assuming C_out <= 128 for safety.
    float reg_y[128] = {0.0f};

    int x_h_w_offset = h_base * W + w_base;
    int x_h_w_offset_1 = (h_base + 1) * W + w_base;
    int x_h_w_offset_2 = h_base * W + (w_base + 1);
    int x_h_w_offset_3 = (h_base + 1) * W + (w_base + 1);

    // Load BN params into registers
    float mean_val = bn_running_mean[tid];
    float var_val = bn_running_var[tid];
    float rsqrt_val = 1.0f / sqrtf(var_val + eps);
    float gamma_val = bn_weight[tid];
    float beta_val = bn_bias[tid];

    for (int c_out = 0; c_out < C_out; ++c_out) {
        float sum = 0.0f;
        
        // Pooling positions
        // pos 0
        {
            float val = x[n * C_in * x_stride_c + tid * x_stride_c + x_h_w_offset];
            float bn_val = (val - mean_val) * rsqrt_val * gamma_val + beta_val;
            float relu_val = fmaxf(0.0f, bn_val);
            sum += relu_val * conv_weight[c_out * C_in + tid];
        }
        // pos 1
        {
            float val = x[n * C_in * x_stride_c + tid * x_stride_c + x_h_w_offset_1];
            float bn_val = (val - mean_val) * rsqrt_val * gamma_val + beta_val;
            float relu_val = fmaxf(0.0f, bn_val);
            sum += relu_val * conv_weight[c_out * C_in + tid];
        }
        // pos 2
        {
            float val = x[n * C_in * x_stride_c + tid * x_stride_c + x_h_w_offset_2];
            float bn_val = (val - mean_val) * rsqrt_val * gamma_val + beta_val;
            float relu_val = fmaxf(0.0f, bn_val);
            sum += relu_val * conv_weight[c_out * C_in + tid];
        }
        // pos 3
        {
            float val = x[n * C_in * x_stride_c + tid * x_stride_c + x_h_w_offset_3];
            float bn_val = (val - mean_val) * rsqrt_val * gamma_val + beta_val;
            float relu_val = fmaxf(0.0f, bn_val);
            sum += relu_val * conv_weight[c_out * C_in + tid];
        }
        reg_y[c_out] = sum / 4.0f;
    }

    // Write output
    int y_idx = n * C_out * y_stride_c + h_prime * W/2 + w_prime;
    for (int c_out = 0; c_out < C_out; ++c_out) {
        y[y_idx + c_out * y_stride_c] = reg_y[c_out];
    }
}

torch::Tensor fused_bn_relu_conv_avgpool_cuda(
    torch::Tensor x,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    torch::Tensor conv_weight,
    float eps)
{
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = conv_weight.size(0);

    auto y = torch::zeros({N, C_out, H/2, W/2}, x.options());

    const int block_size = 32; // C_in is 32
    const int num_blocks_x = N;
    const int num_blocks_y = H/2;
    const int num_blocks_z = W/2;

    dim3 grid(num_blocks_x, num_blocks_y, num_blocks_z);
    dim3 block(block_size);

    fused_bn_relu_conv_avgpool_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        y.data_ptr<float>(),
        N, C_in, C_out, H, W, eps
    );

    return y;
}
"""

cpp_code = """
torch::Tensor fused_bn_relu_conv_avgpool_cuda(
    torch::Tensor x,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    torch::Tensor conv_weight,
    float eps);
"""

# Compile the inline CUDA code
fused_module = load_inline(
    name="fused_bn_relu_conv_avgpool",
    cpp_sources=cpp_code,
    cuda_sources=cuda_code,
    functions=["fused_bn_relu_conv_avgpool_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        """
        :param num_input_features: The number of input feature maps
        :param num_output_features: The number of output feature maps
        """
        super(ModelNew, self).__init__()
        self.num_input_features = num_input_features
        self.num_output_features = num_output_features
        
        # Initialize BatchNorm parameters
        self.bn_weight = nn.Parameter(torch.randn(num_input_features).cuda())
        self.bn_bias = nn.Parameter(torch.randn(num_input_features).cuda())
        self.bn_running_mean = nn.Parameter(torch.zeros(num_input_features).cuda(), requires_grad=False)
        self.bn_running_var = nn.Parameter(torch.ones(num_input_features).cuda(), requires_grad=False)
        
        # Initialize Conv2d parameters (1x1 kernel, no bias)
        self.conv_weight = nn.Parameter(torch.randn(num_output_features, num_input_features).cuda())

    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Downsampled tensor with reduced number of feature maps
        """
        return fused_module.fused_bn_relu_conv_avgpool_cuda(
            x,
            self.bn_weight,
            self.bn_bias,
            self.bn_running_mean,
            self.bn_running_var,
            self.conv_weight,
            1e-5
        )