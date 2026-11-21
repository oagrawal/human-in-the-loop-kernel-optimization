import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source: Fused convolution, min over channels, and double tanh
# Optimized for FP32 on NVIDIA A100 using shared memory tiling and grid-stride loops.
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int N, int C, int H, int W,
    int O, int K, int P, int Q) {
    
    extern __shared__ char sh_mem[];
    float* sh_x = reinterpret_cast<float*>(sh_mem);
    float* sh_w = sh_x + (C + K - 1) * (16 + K - 1) * (16 + K - 1);
    
    // Tile dimensions
    const int TILE_H = 16;
    const int TILE_W = 16;
    const int THREADS = 256; // 16x16 grid
    
    // Grid-stride loop over spatial dimensions and batch
    int total_hw = P * Q;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < N * total_hw; idx += blockDim.x * gridDim.x) {
        int n = idx / total_hw;
        int hw_idx = idx % total_hw;
        int p = hw_idx / Q;
        int q = hw_idx % Q;
        
        // Determine tile start coordinates
        int p_start = (blockIdx.x * TILE_H) + (threadIdx.x / TILE_W);
        int q_start = (blockIdx.y * TILE_W) + (threadIdx.x % TILE_W);
        
        // Ensure we only process valid threads within the block
        if (p < p_start || p >= p_start + TILE_H || q < q_start || q >= q_start + TILE_W) {
            continue;
        }
        
        // Load input tile into shared memory
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                #pragma unroll
                for (int l = 0; l < K; ++l) {
                    int ph = p + k;
                    int pw = q + l;
                    if (ph >= 0 && ph < H && pw >= 0 && pw < W) {
                        int sh_idx = c * (16 + K - 1) * (16 + K - 1) + (ph - p_start) * (16 + K - 1) + (pw - q_start);
                        sh_x[sh_idx] = x[n * C * H * W + c * H * W + ph * W + pw];
                    } else {
                        sh_x[c * (16 + K - 1) * (16 + K - 1) + (ph - p_start) * (16 + K - 1) + (pw - q_start)] = 0.0f;
                    }
                }
            }
        }
        
        // Load weights into shared memory (constant per block)
        #pragma unroll
        for (int o = 0; o < O; ++o) {
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    #pragma unroll
                    for (int l = 0; l < K; ++l) {
                        int sh_w_idx = o * C * K * K + c * K * K + k * K + l;
                        sh_w[sh_w_idx] = w[o * C * K * K + c * K * K + k * K + l];
                    }
                }
            }
        }
        __syncthreads();
        
        // Compute convolution for all output channels and find minimum
        float min_val = INFINITY;
        #pragma unroll
        for (int o = 0; o < O; ++o) {
            float sum = (b != nullptr) ? b[o] : 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    #pragma unroll
                    for (int l = 0; l < K; ++l) {
                        int sh_x_idx = c * (16 + K - 1) * (16 + K - 1) + (k) * (16 + K - 1) + (l);
                        int sh_w_idx = o * C * K * K + c * K * K + k * K + l;
                        sum += sh_x[sh_x_idx] * sh_w[sh_w_idx];
                    }
                }
            }
            if (sum < min_val) {
                min_val = sum;
            }
        }
        
        // Apply tanh twice
        float result = tanhf(tanhf(min_val));
        
        // Write to output
        int out_idx = n * 1 * P * Q + 0 * P * Q + p * Q + q;
        out[out_idx] = result;
    }
}

torch::Tensor fused_conv_min_tanh_forward(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b
) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto O = w.size(0);
    auto K = w.size(2); // Assuming square kernel
    auto P = H - K + 1;
    auto Q = W - K + 1;

    auto out = torch::empty({N, 1, P, Q}, x.options());

    int threads = 256;
    int blocks_x = (P + 15) / 16;
    int blocks_y = (Q + 15) / 16;
    int blocks = blocks_x * blocks_y;
    
    // Calculate shared memory size
    size_t sh_x_size = (C + K - 1) * (16 + K - 1) * (16 + K - 1) * sizeof(float);
    size_t sh_w_size = O * C * K * K * sizeof(float);
    size_t sh_total = sh_x_size + sh_w_size;
    
    dim3 grid(blocks_x, blocks_y);
    dim3 block(threads);
    
    fused_conv_min_tanh_kernel<<<grid, block, sh_total>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W,
        O, K, P, Q
    );
    
    return out;
}
"""

# C++ wrapper source
cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_forward(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh_forward", &fused_conv_min_tanh_forward, "Fused conv, min over channels, and double tanh (CUDA)");
}
"""

# Compile and load the custom extension
_custom_ops = load_inline(
    name='fused_conv_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a fused convolution, min over channels, 
    and double tanh using custom CUDA code with shared memory tiling.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        
        # Initialize weights and bias
        self.register_parameter('weight', nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(out_channels)))

    def forward(self, x):
        # Use fused kernel to compute conv, min over channels, and tanh
        out = _custom_ops.fused_conv_min_tanh_forward(x, self.weight, self.bias)
        return out


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
