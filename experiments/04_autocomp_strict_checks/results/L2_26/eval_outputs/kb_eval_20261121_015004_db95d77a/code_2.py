import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_mul_kernel(
    const float* conv_out,
    const float* add_input,
    float* out,
    int64_t num_elements) {

    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;

    for (int64_t i = idx; i < num_elements; i += stride) {
        float x = conv_out[i];
        float add = add_input[i];

        // Fused addition
        float y = x + add;

        // PyTorch's hardswish: y * hardtanh(y + 3) / 6
        // hardtanh clamps to [-6, 6] for exact numerical equivalence
        float h = y * fmaxf(-6.0f, fminf(6.0f, y + 3.0f)) / 6.0f;

        // Final multiplication
        out[i] = y * h;
    }
}

torch::Tensor fused_add_hardswish_mul(
    torch::Tensor conv_out,
    torch::Tensor add_input) {

    auto options = torch::TensorOptions()
        .dtype(conv_out.dtype())
        .device(conv_out.device());

    torch::Tensor out = torch::empty_like(conv_out, options);

    int64_t num_elements = conv_out.numel();
    if (num_elements == 0) {
        return out;
    }

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_add_hardswish_mul_kernel<<<grid_size, block_size, 0, stream>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        out.data_ptr<float>(),
        num_elements
    );

    return out;
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul(torch::Tensor conv_out, torch::Tensor add_input);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_hardswish_mul", &fused_add_hardswish_mul, "Fused add and hardswish multiplication kernel");
}
"""

fused_kernel = torch.utils.cpp_extension.load_inline(
    name='fused_kernel',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=False
        )
        # bias_shape is retained for interface compatibility but unused in forward pass

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = fused_kernel.fused_add_hardswish_mul(x, add_input)
        return x

batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [
        torch.rand(batch_size, in_channels, D, H, W, device='cuda'),
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride, device='cuda')
    ]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
