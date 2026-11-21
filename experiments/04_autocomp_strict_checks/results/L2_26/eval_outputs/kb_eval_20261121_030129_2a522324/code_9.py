import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>

// Optimization 11: Precompute reciprocal to substitute division with multiplication
constexpr float INV6 = 0.16666666666666666f;

__global__ void fused_add_and_activation_kernel(const float* x, const float* add_input, float* out, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Step 1: Element-wise addition
        float val = x[idx] + add_input[idx];
        
        // Step 2: Compute hardswish(val) = val * relu6(val + 3) / 6
        // Optimization: Substitute division by 6 with multiplication by INV6
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        float hardswish_val = val * relu6 * INV6;
        
        // Step 3: Final multiplication: val * hardswish(val)
        out[idx] = val * hardswish_val;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    
    fused_add_and_activation_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_and_activation", &fused_add_and_activation, "Fused add and hardswish multiplication");
}
"""

cpp_sources = ""

# Compile the fused kernel once at module level
_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that captures a CUDA graph during initialization to eliminate 
    CPU overhead and kernel launch latency on every forward pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = _fused_kernel.fused_add_and_activation
        
        # CUDA Graph buffers (initialized in __init__ per optimization #7)
        self.graph = None
        self.graph_x = None
        self.graph_add = None
        self.graph_out = None
        
        # Capture CUDA graph during initialization
        self._capture_graph()

    def _capture_graph(self):
        dev = torch.device('cuda')
        # Use a representative shape for graph capture. 
        dummy_b, dummy_c = 1, self.conv_transpose.in_channels
        dummy_d, dummy_h, dummy_w = 4, 4, 4
        dummy_x = torch.randn(dummy_b, dummy_c, dummy_d, dummy_h, dummy_w, device=dev)
        
        # Determine output shape after transposed convolution
        conv_out = self.conv_transpose(dummy_x)
        dummy_add = torch.randn_like(conv_out)
        dummy_out = torch.empty_like(conv_out)
        
        # Warmup: compile kernel and ensure memory is ready
        _ = self.conv_transpose(dummy_x)
        torch.cuda.synchronize()
        
        # Capture graph
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            conv_out = self.conv_transpose(dummy_x)
            self.graph_out = self.fused_op(conv_out, dummy_add)
            self.graph_x = dummy_x
            self.graph_add = dummy_add
            
        torch.cuda.synchronize()

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution.
        Returns:
            torch.Tensor: Output tensor after fused addition and custom activation.
        """
        # Copy actual inputs into the graph's pre-allocated buffers
        self.graph_x.copy_(x)
        self.graph_add.copy_(add_input)
        
        # Replay the captured computation (zero CPU overhead)
        self.graph.replay()
        
        return self.graph_out
