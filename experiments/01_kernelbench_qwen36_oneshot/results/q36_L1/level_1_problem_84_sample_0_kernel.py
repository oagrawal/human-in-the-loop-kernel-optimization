import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source for optimized depthwise convolution with bias fusion
depthwise_conv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define BLOCK_X 32
#define BLOCK_Y 32
#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)

#define SHARED_IDX(sy, sx) ((sy) * (BLOCK_X + K - 1) + (sx))

template <int K>
__global__ void depthwise_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch,
    int channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int stride,
    int padding) 
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int bz = blockIdx.z;

    int out_x = bx * BLOCK_X + tx;
    int out_y = by * BLOCK_Y + ty;

    // Check if the output coordinate is within bounds
    if (out_x >= width_out || out_y >= height_out) {
        return;
    }

    int c = bz % channels;
    int b = bz / channels;

    // Input and output pointers for this batch and channel
    const float* in_ptr = input + (b * channels + c) * height_in * width_in;
    const float* w_ptr = weight + c * K * K;
    float bias_val = (bias != nullptr) ? bias[c] : 0.0f;

    // Calculate input coordinates
    int in_y = out_y * stride - padding;
    int in_x = out_x * stride - padding;

    // Shared memory for input tile
    extern __shared__ float s_input[];

    // Load tile into shared memory
    int tile_h = BLOCK_Y + K - 1;
    int tile_w = BLOCK_X + K - 1;
    int tile_size = tile_h * tile_w;

    for (int i = threadIdx.y * BLOCK_X + threadIdx.x; i < tile_size; i += BLOCK_SIZE) {
        int sy = i / tile_w;
        int sx = i % tile_w;

        int global_y = in_y + sy;
        int global_x = in_x + sx;

        float val = 0.0f;
        if (global_y >= 0 && global_y < height_in && global_x >= 0 && global_x < width_in) {
            val = in_ptr[global_y * width_in + global_x];
        }
        s_input[SHARED_IDX(sy, sx)] = val;
    }
    __syncthreads();

    // Compute convolution
    float sum = 0.0f;
    for (int ky = 0; ky < K; ++ky) {
        for (int kx = 0; kx < K; ++kx) {
            float w = w_ptr[ky * K + kx];
            float v = s_input[SHARED_IDX(ty + ky, tx + kx)];
            sum += w * v;
        }
    }

    // Write output
    output[bz * height_out * width_out + out_y * width_out + out_x] = sum + bias_val;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding) 
{
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be on CUDA");
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D tensor");

    auto batch = input.size(0);
    auto channels = input.size(1);
    auto height_in = input.size(2);
    auto width_in = input.size(3);

    auto height_out = (height_in + 2 * padding - kernel_size) / stride + 1;
    auto width_out = (width_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::zeros({batch, channels, height_out, width_out}, input.options());

    dim3 block(BLOCK_X, BLOCK_Y);
    dim3 grid(
        (width_out + BLOCK_X - 1) / BLOCK_X,
        (height_out + BLOCK_Y - 1) / BLOCK_Y,
        batch * channels
    );

    size_t shared_mem_size = (BLOCK_Y + kernel_size - 1) * (BLOCK_X + kernel_size - 1) * sizeof(float);

    if (kernel_size == 3) {
        depthwise_conv2d_kernel<3><<<grid, block, shared_mem_size>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
            output.data_ptr<float>(),
            batch, channels, height_in, width_in, height_out, width_out, stride, padding
        );
    } else if (kernel_size == 5) {
        depthwise_conv2d_kernel<5><<<grid, block, shared_mem_size>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
            output.data_ptr<float>(),
            batch, channels, height_in, width_in, height_out, width_out, stride, padding
        );
    } else {
        // Fallback or error for unsupported kernel sizes
        TORCH_CHECK(false, "Unsupported kernel size");
    }

    return output;
}
"""

depthwise_conv_cpp_source = (
    "torch::Tensor depthwise_conv2d_cuda("
    "torch::Tensor input, torch::Tensor weight, torch::Tensor bias, "
    "int kernel_size, int stride, int padding);"
)

# Compile the inline CUDA code
depthwise_conv = load_inline(
    name="depthwise_conv2d",
    cpp_sources=depthwise_conv_cpp_source,
    cuda_sources=depthwise_conv_source,
    functions=["depthwise_conv2d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Optimized depthwise 2D convolution with custom CUDA operator.
    Fuses convolution and bias addition.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the depthwise 2D convolution using custom CUDA operator.
        """
        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0, device=x.device, dtype=x.dtype)
        
        return depthwise_conv.depthwise_conv2d_cuda(
            x, weight, bias, self.kernel_size, self.stride, self.padding
        )