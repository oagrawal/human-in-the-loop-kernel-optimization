import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for 2D transposed convolution
conv_transpose2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

// Kernel for 2D transposed convolution
__global__ void conv_transpose2d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x;
    
    // Grid dimensions
    int grid_h = gridDim.x;
    int grid_w = gridDim.y;
    int grid_c = gridDim.z;
    
    // Block dimensions
    int block_h = blockDim.y;
    int block_w = blockDim.z;
    
    // Calculate output coordinates
    int c_out = blockIdx.z;
    int h_block = blockIdx.x;
    int w_block = blockIdx.y;
    
    int h_start = h_block * block_h;
    int w_start = w_block * block_w;
    
    // Tile dimensions
    int tile_h = block_h + kernel_h - 1;
    int tile_w = block_w + kernel_w - 1;
    
    // Shared memory for input tile
    extern __shared__ float shared_mem[];
    float* __restrict__ tile = shared_mem;
    
    // Load input tile into shared memory
    // Each thread loads multiple elements
    int tile_size = tile_h * tile_w;
    int elements_per_thread = (tile_size + num_threads - 1) / num_threads;
    
    for (int k = 0; k < elements_per_thread; k++) {
        int idx = tid * elements_per_thread + k;
        if (idx < tile_size) {
            int th = idx / tile_w;
            int tw = idx % tile_w;
            
            // Global input coordinates
            int ih = h_start - pad_h + th;
            int iw = w_start - pad_w + tw;
            
            float val = 0.0f;
            if (ih >= 0 && ih < height_in && iw >= 0 && iw < width_in) {
                // x layout: [N, C, H, W]
                // We are processing a specific batch and channel, but we need to load all channels
                // Actually, we will load all channels in the loop below or here?
                // Better to load all channels in the loop to keep shared memory small?
                // No, we are loading the 2D tile for a specific channel.
                // We need to load for all channels.
                // Let's change strategy: Load tile for channel c_in in the loop.
                // This requires shared memory for one channel's tile.
                // This is better for memory.
            }
            // This loading strategy is for the channel loop approach.
            // We will move the loading inside the channel loop.
        }
    }
    
    // Since we decided to load per channel, we need to adjust the kernel structure.
    // Let's rewrite the kernel to load per channel.
}

// Optimized kernel with channel loop
__global__ void conv_transpose2d_optimized_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x;
    
    int block_h = blockDim.y;
    int block_w = blockDim.z;
    
    int h_block = blockIdx.x;
    int w_block = blockIdx.y;
    int c_out = blockIdx.z;
    int n = blockIdx.w; // Batch dimension
    
    int h_start = h_block * block_h;
    int w_start = w_block * block_w;
    
    int h = h_start + threadIdx.y;
    int w = w_start + threadIdx.z;
    
    // Check bounds
    if (h >= height_out || w >= width_out || n >= batch_size) {
        return;
    }
    
    // Output index
    int out_idx = ((n * out_channels + c_out) * height_out + h) * width_out + w;
    
    float sum = 0.0f;
    
    // Tile dimensions for one channel
    int tile_h = block_h + kernel_h - 1;
    int tile_w = block_w + kernel_w - 1;
    
    // Shared memory for tile
    extern __shared__ float tile[];
    
    // Loop over input channels
    for (int c_in = 0; c_in < in_channels; c_in++) {
        // Load tile for channel c_in
        int tile_size = tile_h * tile_w;
        int elements_per_thread = (tile_size + num_threads - 1) / num_threads;
        
        for (int k = 0; k < elements_per_thread; k++) {
            int idx = tid * elements_per_thread + k;
            if (idx < tile_size) {
                int th = idx / tile_w;
                int tw = idx % tile_w;
                
                int ih = h_start - pad_h + th;
                int iw = w_start - pad_w + tw;
                
                float val = 0.0f;
                if (ih >= 0 && ih < height_in && iw >= 0 && iw < width_in) {
                    val = x[((n * in_channels + c_in) * height_in + ih) * width_in + iw];
                }
                tile[idx] = val;
            }
        }
        __syncthreads();
        
        // Compute partial sum using tile
        int tx = threadIdx.x; // This is not used for tile access, we use 1D index
        // Actually, we need to map (ty, tz) to output (h, w)
        // And map (ty, tz) to tile (th, tw)
        // th = ty + kh
        // tw = tz + kw
        // This assumes block_h, block_w match ty, tz ranges.
        // ty in 0..block_h-1, tz in 0..block_w-1.
        // So tile index = ty * block_w + tz?
        // No, tile is 2D.
        // We need to access tile[th][tw].
        // th = ty + kh.
        // tw = tz + kw.
        // Tile is flattened.
        // tile_idx = th * tile_w + tw.
        
        for (int kh = 0; kh < kernel_h; kh++) {
            int ih_tile_base = threadIdx.y + kh;
            if (ih_tile_base >= tile_h) continue;
            
            int ih_global = h - pad_h + kh;
            if (ih_global < 0 || ih_global >= height_in) continue;
            
            for (int kw = 0; kw < kernel_w; kw++) {
                int iw_tile_base = threadIdx.z + kw;
                if (iw_tile_base >= tile_w) continue;
                
                int iw_global = w - pad_w + kw;
                if (iw_global < 0 || iw_global >= width_in) continue;
                
                int tile_idx = ih_tile_base * tile_w + iw_tile_base;
                float val = tile[tile_idx];
                
                // Weight index
                // weight layout: [C_out, C_in, K_h, K_w]
                int w_idx = ((c_out * in_channels + c_in) * kernel_h + kh) * kernel_w + kw;
                float w_val = weight[w_idx];
                
                sum += val * w_val;
            }
        }
        __syncthreads();
    }
    
    // Add bias
    if (bias != nullptr) {
        sum += bias[c_out];
    }
    
    out[out_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding) {

    auto batch_size = x.size(0);
    auto in_channels = x.size(1);
    auto height_in = x.size(2);
    auto width_in = x.size(3);
    
    auto out_channels = weight.size(0);
    auto kernel_h = weight.size(2);
    auto kernel_w = weight.size(3);
    
    int stride_h = stride[0];
    int stride_w = stride[1];
    int pad_h = padding[0];
    int pad_w = padding[1];
    
    // Calculate output size
    int height_out = (height_in - 1) * stride_h - 2 * pad_h + kernel_h + 1;
    int width_out = (width_in - 1) * stride_w - 2 * pad_w + kernel_w + 1;
    
    auto out = torch::zeros({batch_size, out_channels, height_out, width_out}, x.options());
    
    int block_h = 16;
    int block_w = 32;
    const int block_d = 1;
    
    dim3 block(block_w, block_h, block_d);
    dim3 grid(width_out / block_w, height_out / block_h, out_channels, batch_size);
    
    // Handle non-aligned dimensions
    grid.x = (width_out + block_w - 1) / block_w;
    grid.y = (height_out + block_h - 1) / block_h;
    
    // Shared memory size
    int tile_h = block_h + kernel_h - 1;
    int tile_w = block_w + kernel_w - 1;
    int shared_mem_size = tile_h * tile_w * sizeof(float);
    
    conv_transpose2d_optimized_kernel<<<grid, block, shared_mem_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        height_out,
        width_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w
    );
    
    return out;
}
"""

conv_transpose2d_cpp_source = (
    "torch::Tensor conv_transpose2d_cuda("
    "torch::Tensor x, "
    "torch::Tensor weight, "
    "torch::Tensor bias, "
    "std::vector<int64_t> stride, "
    "std::vector<int64_t> padding);"
)

# Compile the inline CUDA code
conv_transpose2d = load_inline(
    name="conv_transpose2d",
    cpp_sources=conv_transpose2d_cpp_source,
    cuda_sources=conv_transpose2d_source,
    functions=["conv_transpose2d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        
        # Initialize weights and bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x, 
            self.weight, 
            self.bias if self.bias is not None else torch.empty(0), 
            list(self.stride), 
            list(self.padding)
        )

# Test code
batch_size = 8
in_channels = 32
out_channels = 32
kernel_size = (3, 7)
height = 512
width = 1024
stride = (1, 1)
padding = (1, 3)

def get_inputs():
    x = torch.rand(batch_size, in_channels, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]