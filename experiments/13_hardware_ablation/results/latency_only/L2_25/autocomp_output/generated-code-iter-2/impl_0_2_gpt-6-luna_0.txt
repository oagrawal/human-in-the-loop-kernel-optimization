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
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <stdint.h>

        __global__ void conv_min_two_tanh_kernel(
            const float* __restrict__ x,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int in_channels,
            int out_channels,
            int out_height,
            int out_width,
            int kernel_height,
            int kernel_width,
            int64_t xs0, int64_t xs1, int64_t xs2, int64_t xs3,
            int64_t ws0, int64_t ws1, int64_t ws2, int64_t ws3,
            int64_t bs0)
        {
            __shared__ float warp_mins[8];

            const int tid = threadIdx.x;
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int num_warps = blockDim.x >> 5;

            const int batch = blockIdx.y;
            const int64_t pos = blockIdx.x;
            const int oy = static_cast<int>(pos / out_width);
            const int ox = static_cast<int>(pos - static_cast<int64_t>(oy) * out_width);

            float local_min = CUDART_INF_F;

            for (int oc = tid; oc < out_channels; oc += blockDim.x) {
                float acc = bias[static_cast<int64_t>(oc) * bs0];

                for (int ic = 0; ic < in_channels; ++ic) {
                    for (int ky = 0; ky < kernel_height; ++ky) {
                        for (int kx = 0; kx < kernel_width; ++kx) {
                            const int64_t x_offset =
                                static_cast<int64_t>(batch) * xs0 +
                                static_cast<int64_t>(ic) * xs1 +
                                static_cast<int64_t>(oy + ky) * xs2 +
                                static_cast<int64_t>(ox + kx) * xs3;
                            const int64_t w_offset =
                                static_cast<int64_t>(oc) * ws0 +
                                static_cast<int64_t>(ic) * ws1 +
                                static_cast<int64_t>(ky) * ws2 +
                                static_cast<int64_t>(kx) * ws3;

                            acc = fmaf(x[x_offset], weight[w_offset], acc);
                        }
                    }
                }
                local_min = fminf(local_min, acc);
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_min = fminf(
                    local_min,
                    __shfl_down_sync(0xffffffff, local_min, offset));
            }

            if (lane == 0) {
                warp_mins[warp] = local_min;
            }
            __syncthreads();

            if (warp == 0) {
                float block_min =
                    lane < num_warps ? warp_mins[lane] : CUDART_INF_F;

                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    block_min = fminf(
                        block_min,
                        __shfl_down_sync(0xffffffff, block_min, offset));
                }

                if (lane == 0) {
                    const int64_t output_offset =
                        static_cast<int64_t>(batch) * out_height * out_width + pos;
                    output[output_offset] = tanhf(tanhf(block_min));
                }
            }
        }

        torch::Tensor fused_conv_postprocess(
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
            TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                        "expected NCHW input, OIHW weight, and 1D bias");
            TORCH_CHECK(x.device() == weight.device() &&
                        x.device() == bias.device(),
                        "input, weight, and bias must be on the same device");
            TORCH_CHECK(weight.size(1) == x.size(1),
                        "input channel count does not match weight");
            TORCH_CHECK(bias.size(0) == weight.size(0),
                        "bias size does not match output channels");

            c10::cuda::CUDAGuard device_guard(x.device());

            const int batches = static_cast<int>(x.size(0));
            const int in_channels = static_cast<int>(x.size(1));
            const int in_height = static_cast<int>(x.size(2));
            const int in_width = static_cast<int>(x.size(3));
            const int out_channels = static_cast<int>(weight.size(0));
            const int kernel_height = static_cast<int>(weight.size(2));
            const int kernel_width = static_cast<int>(weight.size(3));
            const int out_height = in_height - kernel_height + 1;
            const int out_width = in_width - kernel_width + 1;

            TORCH_CHECK(out_height > 0 && out_width > 0,
                        "kernel must fit within input");
            TORCH_CHECK(out_channels > 0, "out_channels must be positive");

            auto output = torch::empty(
                {batches, 1, out_height, out_width}, x.options());

            int threads = 32;
            while (threads < out_channels && threads < 256) {
                threads <<= 1;
            }

            const int64_t spatial_size =
                static_cast<int64_t>(out_height) * out_width;
            const dim3 grid(
                static_cast<unsigned int>(spatial_size),
                static_cast<unsigned int>(batches));
            const dim3 block(threads);

            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            conv_min_two_tanh_kernel<<<grid, block, 0, stream>>>(
                x.data_ptr<float>(),
                weight.data_ptr<float>(),
                bias.data_ptr<float>(),
                output.data_ptr<float>(),
                in_channels,
                out_channels,
                out_height,
                out_width,
                kernel_height,
                kernel_width,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                weight.stride(0), weight.stride(1),
                weight.stride(2), weight.stride(3),
                bias.stride(0));
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return output;
        }
        """

        _FUSED_CONV_EXT = load_inline(
            name="fused_conv_min_two_tanh_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["fused_conv_postprocess"],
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
        return _get_fused_conv_ext().fused_conv_postprocess(
            x, self.conv.weight, self.conv.bias
        )
