import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: Reads NCHW directly, reduces across C, applies tanh twice.
// Eliminates explicit permutation and reduces global memory passes by 50%.
__global__ void fused_min_tanh_nchw_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        int HW = H * W;
        int n = idx / HW;
        int rem = idx % HW;
        
        // Compute base address for (n, h, w) in NCHW layout:
        // x[n, c, h, w] offset = n*C*H*W + c*H*W + h*W + w
        int base_addr = n * C * HW + rem;
        
        // Initialize min with the first channel value
        float min_val = x[base_addr];
        
        // Reduce across channels with contiguous stride access
        int channel_stride = HW;
        for (int c = 1; c < C; ++c) {
            float val = x[base_addr + c * channel_stride];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        // Apply tanh twice as per original semantics
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_forward(torch::Tensor x) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    // Output shape: (N, 1, H, W) -> linear size N*H*W
    auto out = torch::empty({N, 1, H, W}, x.options());
    
    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;
    
    // Launch single fused kernel
    fused_min_tanh_nchw_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W);
    
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_forward", &fused_min_tanh_forward, "Fused min across channels and double tanh (CUDA)");
}
"""

# Load the custom extension
_custom_ops = load_inline(
    name='fused_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--use_fast_math', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def forward(self, x):
        if self.graph is None:
            raise RuntimeError("CUDA graph has not been captured. Call capture() before inference.")
        # Copy input to pre-allocated buffer for graph replay
        self.graph_input.copy_(x)
        # Replay the captured computation graph
        self.graph.replay()
        return self.graph_output.clone()

    def capture(self, x):
        """Capture the forward pass into a CUDA graph and prepare for inference."""
        # Warmup to compile kernels and stabilize GPU state
        for _ in range(10):
            _ = self.forward(x)

        # Pre-allocate tensors for graph capture to avoid allocation overhead during replay
        self.graph_input = x.clone().detach()
        self.graph_output = self.forward(self.graph_input)

        # Capture graph
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self.forward(self.graph_input)
        
        torch.cuda.synchronize()
        print("CUDA graph captured successfully.")

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
