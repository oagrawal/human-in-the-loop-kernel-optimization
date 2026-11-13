import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for Max Pooling 3D
maxpool3d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void maxpool3d_kernel(const float* x, float* y, int64_t* indices, 
                                 int N, int C, int D_in, int H_in, int W_in,
                                 int D_out, int H_out, int W_out,
                                 int kernel_size, int stride, int padding, int dilation, 
                                 bool return_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D_out * H_out * W_out;

    if (idx < total_elements) {
        // Decode output coordinates
        int n = idx / (C * D_out * H_out * W_out);
        int rem = idx % (C * D_out * H_out * W_out);
        int c = rem / (D_out * H_out * W_out);
        rem = rem % (D_out * H_out * W_out);
        int d = rem / (H_out * W_out);
        rem = rem % (H_out * W_out);
        int h = rem / W_out;
        int w = rem % W_out;

        float max_val = -INFINITY;
        int64_t max_idx = -1;

        // Strides for input tensor
        int stride_N = C * D_in * H_in * W_in;
        int stride_C = D_in * H_in * W_in;
        int stride_D = H_in * W_in;
        int stride_H = W_in;
        int stride_W = 1;

        // Iterate over kernel
        for (int kd = 0; kd < kernel_size; ++kd) {
            int in_d = d * stride + kd * dilation - padding;
            if (in_d < 0 || in_d >= D_in) continue;

            for (int kh = 0; kh < kernel_size; ++kh) {
                int in_h = h * stride + kh * dilation - padding;
                if (in_h < 0 || in_h >= H_in) continue;

                for (int kw = 0; kw < kernel_size; ++kw) {
                    int in_w = w * stride + kw * dilation - padding;
                    if (in_w < 0 || in_w >= W_in) continue;

                    // Calculate global index in input tensor
                    int64_t global_idx = (int64_t)n * stride_N + 
                                         (int64_t)c * stride_C + 
                                         (int64_t)in_d * stride_D + 
                                         (int64_t)in_h * stride_H + 
                                         (int64_t)in_w * stride_W;
                    
                    float val = x[global_idx];
                    if (val > max_val) {
                        max_val = val;
                        max_idx = global_idx;
                    }
                }
            }
        }

        // Write output
        y[idx] = max_val;
        if (return_indices) {
            indices[idx] = max_idx;
        }
    }
}

torch::Tensor maxpool3d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation, bool return_indices, bool ceil_mode) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(x.dim() == 5, "Input tensor must be 5D (N, C, D, H, W)");

    int N = x.size(0);
    int C = x.size(1);
    int D_in = x.size(2);
    int H_in = x.size(3);
    int W_in = x.size(4);

    // Calculate output dimensions
    auto calc_out_size = [&](int in_size) -> int {
        int val = in_size + 2 * padding - dilation * (kernel_size - 1) - 1;
        int out = val / stride + 1;
        if (ceil_mode) {
            out = (val + stride - 1) / stride + 1;
        }
        return out;
    };

    int D_out = calc_out_size(D_in);
    int H_out = calc_out_size(H_in);
    int W_out = calc_out_size(W_in);

    auto y = torch::empty({N, C, D_out, H_out, W_out}, x.options());
    
    torch::Tensor indices;
    if (return_indices) {
        indices = torch::empty({N, C, D_out, H_out, W_out}, torch::dtype(torch::kLong).device(x.device()));
    }

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    const float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    int64_t* indices_ptr = return_indices ? indices.data_ptr<int64_t>() : nullptr;

    maxpool3d_kernel<<<num_blocks, block_size>>>(x_ptr, y_ptr, indices_ptr, 
                                                 N, C, D_in, H_in, W_in,
                                                 D_out, H_out, W_out,
                                                 kernel_size, stride, padding, dilation, 
                                                 return_indices);

    if (return_indices) {
        return std::make_tuple(y, indices);
    } else {
        return y;
    }
}
"""

maxpool3d_cpp_source = (
    "torch::Tensor maxpool3d_cuda(torch::Tensor x, int kernel_size, int stride, int padding, int dilation, bool return_indices, bool ceil_mode);"
)

# Compile the inline CUDA code for Max Pooling 3D
maxpool3d_module = load_inline(
    name="maxpool3d",
    cpp_sources=maxpool3d_cpp_source,
    cuda_sources=maxpool3d_source,
    functions=["maxpool3d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Optimized model that performs Max Pooling 3D using custom CUDA operators.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        """
        Initializes the Max Pooling 3D layer with custom CUDA implementation.

        Args:
            kernel_size (int): Size of the kernel for the max pooling operation.
            stride (int, optional): Stride of the pooling operation. Defaults to None, which means stride is equal to kernel_size.
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
            dilation (int, optional): Spacing between kernel elements. Defaults to 1.
            return_indices (bool, optional): Whether to return indices of the maximum values. Defaults to False.
            ceil_mode (bool, optional): When True, the output size is ceil(input_size / stride) instead of floor. Defaults to False.
        """
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Max Pooling 3D to the input tensor using custom CUDA kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, dim1, dim2, dim3).

        Returns:
            torch.Tensor or tuple: Output tensor with Max Pooling 3D applied.
                                   If return_indices is True, returns (output, indices).
        """
        result = maxpool3d_module.maxpool3d_cuda(
            x, self.kernel_size, self.stride, self.padding, 
            self.dilation, self.return_indices, self.ceil_mode
        )
        return result