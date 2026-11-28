import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_POSTPROCESS_EXT = None


def _get_postprocess_ext():
    global _POSTPROCESS_EXT
    if _POSTPROCESS_EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_postprocess(torch::Tensor x);

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("fused_postprocess", &fused_postprocess);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>

        __global__ void min_and_two_tanh_vectorized_kernel(
            const float* __restrict__ input,
            float* __restrict__ output,
            int channels,
            int spatial_size)
        {
            const int batch = blockIdx.y;

            if ((spatial_size & 3) != 0) {
                const int p0 =
                    blockIdx.x * blockDim.x * 4 + threadIdx.x;

                #pragma unroll
                for (int item = 0; item < 4; ++item) {
                    const int p = p0 + item * blockDim.x;
                    if (p < spatial_size) {
                        const int base =
                            batch * channels * spatial_size + p;

                        float v = input[base];
                        for (int c = 1; c < channels; ++c) {
                            v = fminf(v, input[base + c * spatial_size]);
                        }

                        output[batch * spatial_size + p] =
                            tanhf(tanhf(v));
                    }
                }
                return;
            }

            // When spatial_size is divisible by four, all channel-plane
            // offsets are aligned for float4 accesses.
            const int p =
                blockIdx.x * blockDim.x * 4 + threadIdx.x * 4;
            if (p + 3 >= spatial_size) {
                return;
            }

            const int base = batch * channels * spatial_size + p;
            float4 v = *reinterpret_cast<const float4*>(input + base);

            for (int c = 1; c < channels; ++c) {
                const float4 u = *reinterpret_cast<const float4*>(
                    input + base + c * spatial_size);
                v.x = fminf(v.x, u.x);
                v.y = fminf(v.y, u.y);
                v.z = fminf(v.z, u.z);
                v.w = fminf(v.w, u.w);
            }

            v.x = tanhf(tanhf(v.x));
            v.y = tanhf(tanhf(v.y));
            v.z = tanhf(tanhf(v.z));
            v.w = tanhf(tanhf(v.w));

            *reinterpret_cast<float4*>(
                output + batch * spatial_size + p) = v;
        }

        torch::Tensor fused_postprocess(torch::Tensor x) {
            TORCH_CHECK(x.is_cuda(), "input must be CUDA");
            TORCH_CHECK(x.scalar_type() == at::kFloat,
                        "input must be float32");
            TORCH_CHECK(x.dim() == 4,
                        "input must be four-dimensional");
            TORCH_CHECK(x.is_contiguous(),
                        "input must be contiguous");

            const int batches = static_cast<int>(x.size(0));
            const int channels = static_cast<int>(x.size(1));
            const int height = static_cast<int>(x.size(2));
            const int width = static_cast<int>(x.size(3));
            const int spatial_size = height * width;

            auto output = torch::empty(
                {batches, 1, height, width}, x.options());

            constexpr int THREADS = 256;
            const dim3 block(THREADS);
            const dim3 grid(
                (spatial_size + THREADS * 4 - 1) / (THREADS * 4),
                batches);

            cudaStream_t stream =
                at::cuda::getCurrentCUDAStream().stream();
            min_and_two_tanh_vectorized_kernel<<<grid, block, 0, stream>>>(
                x.data_ptr<float>(),
                output.data_ptr<float>(),
                channels,
                spatial_size);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return output;
        }
        """

        _POSTPROCESS_EXT = load_inline(
            name="fused_min_two_tanh_vectorized_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _POSTPROCESS_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return _get_postprocess_ext().fused_postprocess(x)
