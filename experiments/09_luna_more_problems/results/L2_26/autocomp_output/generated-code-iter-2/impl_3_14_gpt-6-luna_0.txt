import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_postop_ext = None


def _get_fused_postop_ext():
    global _fused_postop_ext
    if _fused_postop_ext is None:
        _fused_postop_ext = load_inline(
            name="modelnew_fused_postop",
            cpp_sources=r"""
                #include <torch/extension.h>

                torch::Tensor fused_postop(torch::Tensor conv, torch::Tensor add);
            """,
            cuda_sources=r"""
                #include <torch/extension.h>
                #include <ATen/cuda/CUDAContext.h>
                #include <c10/cuda/CUDAException.h>
                #include <cstdint>

                __global__ void fused_postop_kernel(
                    const float* __restrict__ conv,
                    const float* __restrict__ add,
                    float* __restrict__ out,
                    int64_t n)
                {
                    const int64_t i =
                        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

                    if (i < n) {
                        const float v = conv[i] + add[i];
                        const float clamp_v = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
                        const float hardswish = (v * clamp_v) / 6.0f;
                        out[i] = v * hardswish;
                    }
                }

                torch::Tensor fused_postop(torch::Tensor conv, torch::Tensor add) {
                    TORCH_CHECK(conv.is_cuda() && add.is_cuda(),
                                "inputs must be CUDA tensors");
                    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                                add.scalar_type() == at::kFloat,
                                "inputs must be float32");
                    TORCH_CHECK(conv.is_contiguous() && add.is_contiguous(),
                                "inputs must be contiguous");
                    TORCH_CHECK(conv.sizes() == add.sizes(),
                                "input shapes must match");

                    auto out = torch::empty_like(conv);
                    const int64_t n = conv.numel();
                    constexpr int threads = 256;

                    if (n > 0) {
                        const int blocks =
                            static_cast<int>((n + threads - 1) / threads);
                        fused_postop_kernel<<<
                            blocks, threads, 0, at::cuda::getCurrentCUDAStream()
                        >>>(
                            conv.data_ptr<float>(),
                            add.data_ptr<float>(),
                            out.data_ptr<float>(),
                            n
                        );
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    }

                    return out;
                }
            """,
            functions=["fused_postop"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _fused_postop_ext


class ModelNew(nn.Module):
    """
    3D transposed convolution followed by an add and fused HardSwish-product.
    """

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
        # Retained to match the original module; it is not used in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        return _get_fused_postop_ext().fused_postop(conv, add_input)
