import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

#define PI 3.14159265358979323846

__global__ void fused_bn_gelu_relu_kernel(float* out, int batch_size, int out_features,
                                          const float* linear_bias, const float* running_mean, const float* running_var,
                                          const float* bn_weight, const float* bn_bias, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx < total) {
        int j = idx / out_features;
        int i = idx % out_features;

        // Apply Linear bias
        float x = out[idx] + linear_bias[i];

        // BatchNorm normalization
        float mean = running_mean[i];
        float var = running_var[i];
        float inv_std = rsqrtf(var + eps);
        x = (x - mean) * inv_std * bn_weight[i] + bn_bias[i];

        // GELU activation
        float x_cubed = x * x * x;
        float tanh_arg = sqrtf(2.0f / PI) * (x + 0.044715f * x_cubed);
        float tanh_val = tanhf(tanh_arg);
        x = 0.5f * x * (1.0f + tanh_val);

        // ReLU activation
        x = fmaxf(0.0f, x);

        out[idx] = x;
    }
}

torch::Tensor fused_gemm_bn_gelu_relu(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                      torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor bn_weight, torch::Tensor bn_bias, float eps) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto out = torch::empty({batch_size, out_features}, input.options());

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;

    // GEMM: out = input @ weight.T
    // cuBLAS expects column-major, but with CUBLAS_OP_T on weight it correctly handles row-major layout
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, batch_size, out_features, in_features,
                &alpha, input.data_ptr<float>(), in_features,
                weight.data_ptr<float>(), out_features,
                &beta, out.data_ptr<float>(), batch_size);

    cublasDestroy(handle);

    int threads = 256;
    int blocks = (batch_size * out_features + threads - 1) / threads;

    fused_bn_gelu_relu_kernel<<<blocks, threads>>>(out.data_ptr<float>(), batch_size, out_features,
                                                   linear_bias.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                                   bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(), eps);

    cudaDeviceSynchronize();
    return out;
}
"""

fused_cpp = "torch::Tensor fused_gemm_bn_gelu_relu(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, float);"

fused_op = load_inline(
    name="fused_gemm_bn_gelu_relu",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_gemm_bn_gelu_relu"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
)


class ModelNew(nn.Module):
    """
    Optimized model that fuses GEMM, BatchNorm, GELU, and ReLU into a single custom CUDA operator.
    Operates in inference mode using running statistics for BatchNorm.
    """
    def __init__(self, in_features, out_features) -> None:
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Learnable parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        # BatchNorm parameters and running statistics
        self.bn_weight = nn.Parameter(torch.ones(out_features))
        self.bn_bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer('running_mean', torch.zeros(out_features))
        self.register_buffer('running_var', torch.ones(out_features))
        
        self.eps = 1e-5

    def forward(self, x):
        return fused_op.fused_gemm_bn_gelu_relu(
            x, self.weight, self.bias,
            self.running_mean, self.running_var,
            self.bn_weight, self.bn_bias, self.eps
        )