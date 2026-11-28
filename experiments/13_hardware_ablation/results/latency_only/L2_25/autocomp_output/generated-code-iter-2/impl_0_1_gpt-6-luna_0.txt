import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_FUSED_CONV_EXT = None


def _get_fused_conv_ext():
    global _FUSED_CONV_EXT
    if _FUSED_CONV_EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_conv_postprocess(
            torch::Tensor x,
            torch::Tensor weight,
            torch::Tensor bias);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_conv_postprocess", &fused_conv_postprocess);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>

        __device__ __forceinline__ float nan_propagating_min(float a, float b) {
            if (isnan(a) || isnan(b)) {
                return CUDART_NAN_F;
            }
            return fminf(a, b);
        }

        // Each warp computes one output spatial position. Its lanes process
        // output channels, then reduce their partial minima across the warp.
        __global__ void fused_conv_kernel(
            const float* __restrict__ input,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int in_channels,
            int out_channels,
            int height,
            int width,
            int kernel_h,
            int kernel_w,
            int out_height,
            int out_width,
            long long total_positions)
        {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const long long p = static_cast<long long>(blockIdx.x) * 4 + warp;

            if (p >= total_positions) {
                return;
            }

            const int out_spatial = out_height * out_width;
            const int batch = static_cast<int>(p / out_spatial);
            const int out_y = static_cast<int>((p % out_spatial) / out_width);
            const int out_x = static_cast<int>(p % out_width);

            float local_min = CUDART_INF_F;

            for (int oc = lane; oc < out_channels; oc += 32) {
                float acc = bias[oc];

                for (int ic = 0; ic < in_channels; ++ic) {
                    for (int ky = 0; ky < kernel_h; ++ky) {
                        for (int kx = 0; kx < kernel_w; ++kx) {
                            const long long input_offset =
                                ((static_cast<long long>(batch) * in_channels + ic)
                                    * height + out_y + ky) * width + out_x + kx;
                            const long long weight_offset =
                                ((static_cast<long long>(oc) * in_channels + ic)
                                    * kernel_h + ky) * kernel_w + kx;

                            acc = fmaf(input[input_offset], weight[weight_offset], acc);
                        }
                }

                local_min = nan_propagating_min(local_min, acc);
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, local_min, offset);
                local_min = nan_propagating_min(local_min, other);
            }

            if (lane == 0) {
                output[p] = tanhf(tanhf(local_min));
            }
        }

        torch::Tensor fused_conv_postprocess(
            torch::Tensor x,
            torch::Tensor weight,
            torch::Tensor bias)
        {
            TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                        "input and parameters must be CUDA tensors");
            TORCH_CHECK(x.scalar_type() == at::kFloat &&
                        weight.scalar_type() == at::kFloat &&
                        bias.scalar_type() == at::kFloat,
                        "input and parameters must be float32");
            TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                        "expected 4D input/weight and 1D bias");
            TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                        bias.is_contiguous(),
                        "input and parameters must be contiguous");

            const int batches = static_cast<int>(x.size(0));
            const int in_channels = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));
            const int out_channels = static_cast<int>(weight.size(0));
            const int kernel_h = static_cast<int>(weight.size(2));
            const int kernel_w = static_cast<int>(weight.size(3));
            const int out_height = height - kernel_h + 1;
            const int out_width = width - kernel_w + 1;

            TORCH_CHECK(weight.size(1) == in_channels, "channel mismatch");
            TORCH_CHECK(bias.numel() == out_channels, "bias size mismatch");
            TORCH_CHECK(out_height > 0 && out_width > 0,
                        "kernel exceeds input size");

            auto output = torch::empty(
                {batches, 1, out_height, out_width}, x.options());

            const long long total_positions =
                static_cast<long long>(batches) * out_height * out_width;
            const int threads = 128;  // Four warps, each handling one position.
            const int blocks = static_cast<int>((total_positions + 3) / 4);

            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            fused_conv_kernel<<<blocks, threads, 0, stream>>>(
                x.data_ptr<float>(),
                weight.data_ptr<float>(),
                bias.data_ptr<float>(),
                output.data_ptr<float>(),
                in_channels,
                out_channels,
                height,
                width,
                kernel_h,
                kernel_w,
                out_height,
                out_width,
                total_positions);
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
        return _get_fused_conv_ext().fused_conv_postprocess(
            x,
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )
