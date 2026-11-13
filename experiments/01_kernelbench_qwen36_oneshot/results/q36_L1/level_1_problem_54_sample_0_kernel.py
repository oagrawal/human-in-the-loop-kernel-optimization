import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA implementation for 3D Convolution using Im2Col + CUBLAS
custom_conv3d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>

// Im2Col kernel for 3D convolution
// Each thread computes one element of the column matrix
__global__ void im2col_3d_kernel(
    const float* x,
    float* cols,
    int N, int C, int D, int H, int W,
    int K, int stride, int padding, int dilation,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K_dim = C * K * K * K;
    int M = N * D_out * H_out * W_out;
    int total_cols = M * K_dim;

    if (idx >= total_cols) return;

    int row = idx / K_dim;
    int col = idx % K_dim;

    // Decode output position (n, d, h, w)
    int n = row / (D_out * H_out * W_out);
    int rem = row % (D_out * H_out * W_out);
    int d = rem / (H_out * W_out);
    int h = (rem % (H_out * W_out)) / W_out;
    int w = rem % W_out;

    // Decode weight position (c_in, k_d, k_h, k_w)
    int c_in = col / (K * K * K);
    int k_rem = col % (K * K * K);
    int k_d = k_rem / (K * K);
    int k_h = (k_rem / K) % K;
    int k_w = k_rem % K;

    // Compute input coordinates
    int d_in = d * stride - padding + k_d * dilation;
    int h_in = h * stride - padding + k_h * dilation;
    int w_in = w * stride - padding + k_w * dilation;

    // Check bounds
    if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        // Linear index in input tensor
        int x_idx = ((n * C + c_in) * D + d_in) * H * W + h_in * W + w_in;
        cols[idx] = x[x_idx];
    } else {
        cols[idx] = 0.0f;
    }
}

torch::Tensor custom_conv3d_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    // Check inputs
    TORCH_CHECK(x.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(w.is_cuda(), "Weight must be on CUDA");
    TORCH_CHECK(b.is_cuda(), "Bias must be on CUDA");

    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);

    auto C_out = w.size(0);
    auto C_in = w.size(1) * groups;
    auto K = w.size(2);

    TORCH_CHECK(C == C_in, "Input channels must match weight channels * groups");

    // Compute output dimensions
    auto D_out = (D + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    auto H_out = (H + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    auto W_out = (W + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    // Allocate columns tensor
    // Shape: [N * D_out * H_out * W_out, C * K^3]
    int M = N * D_out * H_out * W_out;
    int K_dim = C * K * K * K;
    auto cols = torch::zeros({M, K_dim}, x.options());

    // Launch Im2Col kernel
    int block_size = 256;
    int num_blocks = (M * K_dim + block_size - 1) / block_size;
    im2col_3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        cols.data_ptr<float>(),
        N, C, D, H, W,
        K, stride, padding, dilation,
        D_out, H_out, W_out
    );
    cudaDeviceSynchronize();

    // Prepare CUBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH); // Use TF32 tensor cores for speedup if available

    // Allocate output tensor
    // Shape: [N * D_out * H_out * W_out, C_out]
    auto out_cols = torch::zeros({M, C_out}, x.options());

    float alpha = 1.0f;
    float beta = 0.0f;

    // Perform GEMM for each group
    // Input cols shape: [M, C * K^3]
    // Weight shape: [C_out, C_in/groups, K, K, K] -> reshaped to [C_out/groups, C_in/groups * K^3]
    // Output shape: [M, C_out]

    auto w_ptr = w.data_ptr<float>();
    auto out_ptr = out_cols.data_ptr<float>();
    auto cols_ptr = cols.data_ptr<float>();

    int C_in_group = C / groups;
    int C_out_group = C_out / groups;
    int K_group = C_in_group * K * K * K;

    // Strides for GEMM
    // A (cols): M x K_group
    // B (w): K_group x C_out_group
    // C (out): M x C_out_group
    int lda = M;
    int ldb = K_group;
    int ldc = M;

    int col_offset = 0;
    int w_offset = 0;
    int out_offset = 0;

    for (int g = 0; g < groups; ++g) {
        // GEMM: C = alpha * A * B + beta * C
        // A = cols[:, col_offset : col_offset + K_group]
        // B = w[w_offset : w_offset + C_out_group, :] reshaped
        // C = out_cols[:, out_offset : out_offset + C_out_group]
        
        // Note: CUBLAS uses column-major. We need to transpose B.
        // B is [C_out_group, K_group] in row-major (PyTorch).
        // In column-major, this is [K_group, C_out_group] with transposed data.
        // Actually, easier: call SGEMM with trans='T' for B.
        // CUBLAS: C = alpha * A * B^T + beta * C
        // where A is [M, K_group], B is [C_out_group, K_group], C is [M, C_out_group]
        // This matches our shapes directly if we pass B as is and use trans='T'.
        
        cublasSgemm(handle,
                    CUBLAS_OP_N, // No transpose for A
                    CUBLAS_OP_T, // Transpose B
                    M,           // m
                    C_out_group, // n
                    K_group,     // k
                    &alpha,
                    cols_ptr + col_offset, lda,
                    w_ptr + w_offset, ldb,
                    &beta,
                    out_ptr + out_offset, ldc);

        col_offset += K_group;
        w_offset += C_out_group * C_in_group * K * K * K;
        out_offset += C_out_group;
    }

    cublasDestroy(handle);

    // Add bias
    if (b.numel() > 0) {
        // Bias is [C_out]. We need to add it to each row of out_cols.
        // out_cols shape: [M, C_out]
        // This is a simple broadcast add.
        auto bias_expanded = b.reshape({1, C_out});
        auto out_with_bias = out_cols + bias_expanded;
        
        // Reshape to final output shape
        // [N, C_out, D_out, H_out, W_out]
        auto out = out_with_bias.reshape({N, C_out, D_out, H_out, W_out});
        return out;
    } else {
        // No bias
        auto out = out_cols.reshape({N, C_out, D_out, H_out, W_out});
        return out;
    }
}
"""

custom_conv3d_cpp_source = (
    "torch::Tensor custom_conv3d_cuda("
    "torch::Tensor x, torch::Tensor w, torch::Tensor b,"
    "int stride, int padding, int dilation, int groups);"
)

# Compile the inline CUDA code
custom_conv3d = load_inline(
    name="custom_conv3d",
    cpp_sources=custom_conv3d_cpp_source,
    cuda_sources=custom_conv3d_source,
    functions=["custom_conv3d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
)


class ModelNew(nn.Module):
    """
    Optimized 3D Convolution Model using custom CUDA operators (Im2Col + CUBLAS).
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Store parameters for the custom op
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        # Initialize weight and bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=0.0)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the optimized 3D convolution.
        """
        return custom_conv3d.custom_conv3d_cuda(
            x,
            self.weight,
            self.bias if self.bias is not None else torch.empty(0, device=x.device),
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )

import math