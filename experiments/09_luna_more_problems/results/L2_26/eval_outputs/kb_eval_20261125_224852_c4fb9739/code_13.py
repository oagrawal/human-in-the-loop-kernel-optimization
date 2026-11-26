import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_ext = None


def _get_fused_extension():
    global _fused_ext
    if _fused_ext is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_add_hardswish(
            torch::Tensor conv,
            torch::Tensor add_input);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_add_hardswish", &fused_add_hardswish);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda_runtime.h>

        __device__ __forceinline__ float fused_value(float v) {
            const float gate = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
            const float hard_swish = v * gate / 6.0f;
            return v * hard_swish;
        }

        __global__ void fused_add_hardswish_kernel(
            const float4* __restrict__ conv,
            const float4* __restrict__ add_input,
            float4* __restrict__ output,
            int64_t n4) {
            const int64_t i =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n4) {
                return;
            }

            const float4 a = conv[i];
            const float4 b = add_input[i];

            float4 out;
            out.x = fused_value(a.x + b.x);
            out.y = fused_value(a.y + b.y);
            out.z = fused_value(a.z + b.z);
            out.w = fused_value(a.w + b.w);
            output[i] = out;
        }

        torch::Tensor fused_add_hardswish(
            torch::Tensor conv,
            torch::Tensor add_input) {
            TORCH_CHECK(conv.is_cuda() && add_input.is_cuda(),
                        "inputs must be CUDA tensors");
            TORCH_CHECK(conv.device() == add_input.device(),
                        "inputs must be on the same CUDA device");
            TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                        add_input.scalar_type() == at::kFloat,
                        "inputs must be float32");
            TORCH_CHECK(conv.is_contiguous() && add_input.is_contiguous(),
                        "inputs must be contiguous");
            TORCH_CHECK(conv.sizes() == add_input.sizes(),
                        "input shapes must match");
            TORCH_CHECK(conv.numel() % 4 == 0,
                        "element count must be divisible by four");

            c10::cuda::CUDAGuard device_guard(conv.device());
            auto output = torch::empty_like(conv);

            const int64_t n4 = conv.numel() / 4;
            constexpr int threads = 256;
            const int blocks =
                static_cast<int>((n4 + threads - 1) / threads);

            fused_add_hardswish_kernel<<<
                blocks, threads, 0, at::cuda::getCurrentCUDAStream()
            >>>(
                reinterpret_cast<const float4*>(conv.data_ptr<float>()),
                reinterpret_cast<const float4*>(add_input.data_ptr<float>()),
                reinterpret_cast<float4*>(output.data_ptr<float>()),
                n4);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return output;
        }
        """

        _fused_ext = load_inline(
            name="fused_add_hardswish_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _fused_ext


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        # Retained to match the original module; this parameter is unused.
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._fused = _get_fused_extension()

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        return self._fused.fused_add_hardswish(conv, add_input)
