import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>

__global__ void fused_add_and_activation_kernel(const float* __restrict__ x,
                                                const float* __restrict__ add_input,
                                                float* __restrict__ out,
                                                int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_threads = (int64_t)blockDim.x * gridDim.x;
    int64_t num_float4 = num_elements / 4;

    // Vectorized coalesced access: process 4 elements per thread
    for (int64_t i = idx; i < num_float4; i += total_threads) {
        float4 x4 = reinterpret_cast<const float4*>(x)[i];
        float4 a4 = reinterpret_cast<const float4*>(add_input)[i];

        // Step 1: Element-wise addition
        float v0 = x4.x + a4.x;
        float v1 = x4.y + a4.y;
        float v2 = x4.z + a4.z;
        float v3 = x4.w + a4.w;

        // Step 2: Compute hardswish(val) = val * relu6(val + 3) / 6
        float h0 = v0 * fmaxf(0.0f, fminf(v0 + 3.0f, 6.0f)) / 6.0f;
        float h1 = v1 * fmaxf(0.0f, fminf(v1 + 3.0f, 6.0f)) / 6.0f;
        float h2 = v2 * fmaxf(0.0f, fminf(v2 + 3.0f, 6.0f)) / 6.0f;
        float h3 = v3 * fmaxf(0.0f, fminf(v3 + 3.0f, 6.0f)) / 6.0f;

        // Step 3: Final multiplication: val * hardswish(val)
        reinterpret_cast<float4*>(out)[i] = make_float4(v0 * h0, v1 * h1, v2 * h2, v3 * h3);
    }

    // Handle remainder elements safely
    for (int64_t i = num_float4 * 4 + idx; i < num_elements; i += total_threads) {
        float val = x[i] + add_input[i];
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        float hardswish_val = val * relu6 / 6.0f;
        out[i] = val * hardswish_val;
    }
}

torch::Tensor fused_add_and_activation(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    if (num_elements == 0) return out;

    // Adjust thread count to match vectorized processing (4 elements/thread)
    int totalThreads = (num_elements + 3) / 4;
    int blockSize = 256;
    int gridSize = (totalThreads + blockSize - 1) / blockSize;

    fused_add_and_activation_kernel<<<gridSize, blockSize>>>(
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

cpp_sources = []

_fused_kernel = load_inline(
    name='fused_add_activation',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_source,
    functions=["fused_add_and_activation"],
    extra_cuda_cflags=['-O3', '-arch=sm_80'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = _fused_kernel.fused_add_and_activation

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        # Guarantee contiguous memory layout for warp-level coalescing
        x = x.contiguous()
        add_input = add_input.contiguous()
        x = self.fused_op(x, add_input)
        return x
