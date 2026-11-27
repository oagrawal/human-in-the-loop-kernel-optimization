import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_ext = None


def _load_extension():
    global _ext
    if _ext is None:
        cpp_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <cuda_runtime.h>

        void fused_tanh_kernel_launcher(
            const float* input,
            float* output,
            int64_t n,
            cudaStream_t stream);

        torch::Tensor fused_tanh(torch::Tensor input) {
            TORCH_CHECK(input.is_cuda(), "input must be CUDA");
            TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
            TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

            c10::cuda::CUDAGuard device_guard(input.device());
            auto output = torch::empty_like(input);

            fused_tanh_kernel_launcher(
                input.data_ptr<float>(),
                output.data_ptr<float>(),
                input.numel(),
                at::cuda::getCurrentCUDAStream().stream());

            return output;
        }
        """

        cuda_sources = r"""
        #include <cuda_runtime.h>
        #include <cstdint>

        __global__ void fused_tanh_kernel(
            const float* __restrict__ input,
            float* __restrict__ output,
            int64_t n) {
            int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n) {
                float t = tanhf(input[i]);
                output[i] = tanhf(t);
            }
        }

        void fused_tanh_kernel_launcher(
            const float* input,
            float* output,
            int64_t n,
            cudaStream_t stream) {
            constexpr int threads = 256;
            int blocks = static_cast<int>((n + threads - 1) / threads);
            fused_tanh_kernel<<<blocks, threads, 0, stream>>>(input, output, n);
        }
        """

        _ext = load_inline(
            name="fused_tanh_after_min_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["fused_tanh"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

        # Allow cuDNN to use TF32 tensor-core convolution where appropriate.
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        x = torch.min(x, dim=1, keepdim=True)[0]

        # The custom kernel expects contiguous input and fuses both tanh calls.
        x = x.contiguous()
        return _load_extension().fused_tanh(x)
