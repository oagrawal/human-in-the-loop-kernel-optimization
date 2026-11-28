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
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <float.h>
        #include <stdint.h>

        __device__ __forceinline__ float conv_channel_min_candidate(
            const float* __restrict__ input,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            int channels_in,
            int channels_out,
            int height,
            int width,
            int kernel_h,
            int kernel_w,
            int output_w,
            int batch,
            int output_y,
            int output_x,
            int channel_start,
            int channel_step)
        {
            float local_min = FLT_MAX;

            for (int oc = channel_start; oc < channels_out; oc += channel_step) {
                float acc = 0.0f;

                for (int ic = 0; ic < channels_in; ++ic) {
                    for (int ky = 0; ky < kernel_h; ++ky) {
                        const int input_y = output_y + ky;
                        for (int kx = 0; kx < kernel_w; ++kx) {
                            const int input_x = output_x + kx;

                            const int64_t input_offset =
                                ((int64_t)batch * channels_in + ic) * height * width
                                + (int64_t)input_y * width + input_x;

                            const int64_t weight_offset =
                                ((int64_t)oc * channels_in + ic) * kernel_h * kernel_w
                                + (int64_t)ky * kernel_w + kx;

                            acc = fmaf(input[input_offset], weight[weight_offset], acc);
                        }
                    }
                }

                acc += bias[oc];
                local_min = fminf(local_min, acc);
            }

            return local_min;
        }

        __global__ void fused_conv_scalar_kernel(
            const float* __restrict__ input,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int channels_in,
            int channels_out,
            int height,
            int width,
            int kernel_h,
            int kernel_w,
            int output_h,
            int output_w,
            int64_t total_pixels)
        {
            const int64_t pixel =
                (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (pixel >= total_pixels) {
                return;
            }

            const int64_t pixels_per_batch = (int64_t)output_h * output_w;
            const int batch = static_cast<int>(pixel / pixels_per_batch);
            const int spatial = static_cast<int>(pixel % pixels_per_batch);
            const int output_y = spatial / output_w;
            const int output_x = spatial % output_w;

            const float v = conv_channel_min_candidate(
                input, weight, bias,
                channels_in, channels_out,
                height, width, kernel_h, kernel_w, output_w,
                batch, output_y, output_x,
                0, 1);

            output[pixel] = tanhf(tanhf(v));
        }

        __global__ void fused_conv_warp_kernel(
            const float* __restrict__ input,
            const float* __restrict__ weight,
            const float* __restrict__ bias,
            float* __restrict__ output,
            int channels_in,
            int channels_out,
            int height,
            int width,
            int kernel_h,
            int kernel_w,
            int output_h,
            int output_w,
            int64_t total_pixels)
        {
            constexpr int WARPS_PER_BLOCK = 8;
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t pixel =
                (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp;

            if (pixel >= total_pixels) {
                return;
            }

            const int64_t pixels_per_batch = (int64_t)output_h * output_w;
            const int batch = static_cast<int>(pixel / pixels_per_batch);
            const int spatial = static_cast<int>(pixel % pixels_per_batch);
            const int output_y = spatial / output_w;
            const int output_x = spatial % output_w;

            float local_min = conv_channel_min_candidate(
                input, weight, bias,
                channels_in, channels_out,
                height, width, kernel_h, kernel_w, output_w,
                batch, output_y, output_x,
                lane, 32);

            for (int offset = 16; offset > 0; offset >>= 1) {
                local_min = fminf(
                    local_min,
                    __shfl_down_sync(0xffffffff, local_min, offset));
            }

            if (lane == 0) {
                output[pixel] = tanhf(tanhf(local_min));
            }
        }

        torch::Tensor fused_conv_postprocess(
            torch::Tensor x,
            torch::Tensor weight,
            torch::Tensor bias)
        {
            TORCH_CHECK(x.is_cuda(), "input must be CUDA");
            TORCH_CHECK(weight.is_cuda() && bias.is_cuda(),
                        "weight and bias must be CUDA");
            TORCH_CHECK(x.scalar_type() == at::kFloat,
                        "input must be float32");
            TORCH_CHECK(weight.scalar_type() == at::kFloat,
                        "weight must be float32");
            TORCH_CHECK(bias.scalar_type() == at::kFloat,
                        "bias must be float32");
            TORCH_CHECK(x.dim() == 4, "input must be four-dimensional");
            TORCH_CHECK(weight.dim() == 4, "weight must be four-dimensional");
            TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
            TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
            TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
            TORCH_CHECK(x.device() == weight.device() &&
                        x.device() == bias.device(),
                        "input, weight, and bias must be on the same device");

            const c10::cuda::CUDAGuard device_guard(x.device());

            const int batches = static_cast<int>(x.size(0));
            const int channels_in = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));
            const int channels_out = static_cast<int>(weight.size(0));
            const int kernel_h = static_cast<int>(weight.size(2));
            const int kernel_w = static_cast<int>(weight.size(3));

            TORCH_CHECK(channels_in == weight.size(1),
                        "input and weight channel counts do not match");
            TORCH_CHECK(bias.numel() == channels_out,
                        "bias size does not match output channels");

            const int output_h = height - kernel_h + 1;
            const int output_w = width - kernel_w + 1;
            TORCH_CHECK(output_h > 0 && output_w > 0,
                        "kernel must fit inside the input");

            auto output = torch::empty(
                {batches, 1, output_h, output_w}, x.options());

            const int64_t total_pixels =
                (int64_t)batches * output_h * output_w;

            if (total_pixels > 0) {
                cudaStream_t stream =
                    at::cuda::getCurrentCUDAStream().stream();

                if (channels_out < 8) {
                    constexpr int THREADS = 256;
                    const int blocks = static_cast<int>(
                        (total_pixels + THREADS - 1) / THREADS);

                    fused_conv_scalar_kernel<<<blocks, THREADS, 0, stream>>>(
                        x.data_ptr<float>(),
                        weight.data_ptr<float>(),
                        bias.data_ptr<float>(),
                        output.data_ptr<float>(),
                        channels_in, channels_out,
                        height, width, kernel_h, kernel_w,
                        output_h, output_w, total_pixels);
                } else {
                    constexpr int THREADS = 256;
                    constexpr int WARPS_PER_BLOCK = THREADS / 32;
                    const int blocks = static_cast<int>(
                        (total_pixels + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

                    fused_conv_warp_kernel<<<blocks, THREADS, 0, stream>>>(
                        x.data_ptr<float>(),
                        weight.data_ptr<float>(),
                        bias.data_ptr<float>(),
                        output.data_ptr<float>(),
                        channels_in, channels_out,
                        height, width, kernel_h, kernel_w,
                        output_h, output_w, total_pixels);
                }

                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }

            return output;
        }
        """

        _FUSED_CONV_EXT = load_inline(
            name="fused_conv_postprocess_ext",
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
            x, self.conv.weight, self.conv.bias
        )
