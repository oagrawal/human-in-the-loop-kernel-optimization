import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_FUSED_CONV_EXT = None


def _get_fused_conv_ext():
    global _FUSED_CONV_EXT
    if _FUSED_CONV_EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_conv_min_tanh(
            torch::Tensor x,
            torch::Tensor weight,
            torch::Tensor bias);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_conv_min_tanh", &fused_conv_min_tanh);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <cstdint>

        __global__ void fused_conv_min_tanh_kernel(
            const float* __restrict__ x,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int batches,
            int in_channels,
            int out_channels,
            int height,
            int width,
            int kernel_h,
            int kernel_w,
            int out_h,
            int out_w)
        {
            const int64_t spatial = static_cast<int64_t>(out_h) * out_w;
            const int64_t total = static_cast<int64_t>(batches) * spatial;
            const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x
                            + threadIdx.x;
            if (p >= total) {
                return;
            }

            const int batch = static_cast<int>(p / spatial);
            const int oy = static_cast<int>((p % spatial) / out_w);
            const int ox = static_cast<int>(p % out_w);

            float minimum = 3.402823466e+38F;

            for (int oc = 0; oc < out_channels; ++oc) {
                float acc = 0.0f;

                for (int ic = 0; ic < in_channels; ++ic) {
                    for (int ky = 0; ky < kernel_h; ++ky) {
                        const int iy = oy + ky;
                        for (int kx = 0; kx < kernel_w; ++kx) {
                            const int ix = ox + kx;
                            const int64_t x_idx =
                                ((static_cast<int64_t>(batch) * in_channels + ic)
                                  * height + iy) * width + ix;
                            const int64_t w_idx =
                                ((static_cast<int64_t>(oc) * in_channels + ic)
                                  * kernel_h + ky) * kernel_w + kx;
                            acc = fmaf(x[x_idx], weight[w_idx], acc);
                        }
                    }
                }

                minimum = fminf(minimum, acc + bias[oc]);
            }

            output[p] = tanhf(tanhf(minimum));
        }

        torch::Tensor fused_conv_min_tanh(
            torch::Tensor x,
            torch::Tensor weight,
            torch::Tensor bias)
        {
            TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                        "input, weight, and bias must be CUDA tensors");
            TORCH_CHECK(x.scalar_type() == at::kFloat &&
                        weight.scalar_type() == at::kFloat &&
                        bias.scalar_type() == at::kFloat,
                        "input, weight, and bias must be float32");
            TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                        "input and weight must be four-dimensional");
            TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                        bias.is_contiguous(),
                        "input, weight, and bias must be contiguous");

            c10::cuda::CUDAGuard device_guard(x.device());

            const int batches = static_cast<int>(x.size(0));
            const int in_channels = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));
            const int out_channels = static_cast<int>(weight.size(0));
            const int kernel_h = static_cast<int>(weight.size(2));
            const int kernel_w = static_cast<int>(weight.size(3));
            const int out_h = height - kernel_h + 1;
            const int out_w = width - kernel_w + 1;

            TORCH_CHECK(out_h > 0 && out_w > 0,
                        "kernel must fit inside the input");
            TORCH_CHECK(weight.size(1) == in_channels,
                        "weight input channels must match input channels");
            TORCH_CHECK(bias.numel() == out_channels,
                        "bias size must match output channels");

            auto output = torch::empty(
                {batches, 1, out_h, out_w}, x.options());

            const int64_t total =
                static_cast<int64_t>(batches) * out_h * out_w;
            if (total == 0) {
                return output;
            }

            constexpr int THREADS = 256;
            const int blocks = static_cast<int>((total + THREADS - 1) / THREADS);

            fused_conv_min_tanh_kernel<<<
                blocks, THREADS, 0,
                at::cuda::getCurrentCUDAStream().stream()>>>(
                    x.data_ptr<float>(),
                    weight.data_ptr<float>(),
                    bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    batches,
                    in_channels,
                    out_channels,
                    height,
                    width,
                    kernel_h,
                    kernel_w,
                    out_h,
                    out_w);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return output;
        }
        """

        _FUSED_CONV_EXT = load_inline(
            name="fused_conv_min_two_tanh_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _FUSED_CONV_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        return _get_fused_conv_ext().fused_conv_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
        )
