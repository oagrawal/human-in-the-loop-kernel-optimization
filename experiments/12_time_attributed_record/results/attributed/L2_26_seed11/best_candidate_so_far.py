import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_ext = None


def _get_extension():
    global _ext
    if _ext is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor fused_layout_epilogue(
            torch::Tensor conv,
            torch::Tensor add_input,
            torch::Tensor conv_bias
        );
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <stdint.h>

        __device__ __forceinline__ void cp_async_16(
            float* shared_dst,
            const float* global_src
        ) {
            const unsigned int shared_addr =
                static_cast<unsigned int>(__cvta_generic_to_shared(shared_dst));
            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 16;"
                :
                : "r"(shared_addr), "l"(global_src)
                : "memory"
            );
        }

        __device__ __forceinline__ float epilogue_value(
            float conv_value,
            float add_value,
            float bias_value
        ) {
            float z = conv_value + bias_value;
            z = z + add_value;

            const float gate = fminf(6.0f, fmaxf(0.0f, z + 3.0f));
            const float hardswish = (z * gate) / 6.0f;
            return z * hardswish;
        }

        __global__ void fused_layout_epilogue_kernel(
            const float* __restrict__ conv_cl,
            const float* __restrict__ add_nchw,
            const float* __restrict__ bias,
            float* __restrict__ output_nchw,
            int64_t N,
            int64_t C,
            int64_t spatial
        ) {
            // A 36-float row stride keeps each row 16-byte aligned.
            __shared__ float tile[32][36];

            const int64_t n = static_cast<int64_t>(blockIdx.z);
            const int64_t spatial_base = static_cast<int64_t>(blockIdx.x) * 32;
            const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * 32;

            const int tid = threadIdx.y * 8 + threadIdx.x;
            const int local_s = tid / 8;
            const int local_group = tid % 8;
            const int local_c = local_group * 4;

            const int64_t s = spatial_base + local_s;
            const int64_t c = channel_base + local_c;

            // Each thread stages four adjacent channels. Use a 16-byte
            // asynchronous copy when both the group and global address allow it.
            if (s < spatial && c + 3 < C) {
                const int64_t conv_idx = (n * spatial + s) * C + c;
                const float* src = conv_cl + conv_idx;

                if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                    cp_async_16(&tile[local_s][local_c], src);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        tile[local_s][local_c + k] = src[k];
                    }
                }
            } else if (s < spatial) {
                // Handle a partial channel group without reading past C.
                const int64_t conv_idx = (n * spatial + s) * C + c;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (c + k < C) {
                        tile[local_s][local_c + k] = conv_cl[conv_idx + k];
                    }
                }
            }

            asm volatile("cp.async.commit_group;" ::: "memory");

            // Load independent epilogue inputs while asynchronous copies run.
            const int epilogue_local_s = threadIdx.x * 4;
            const int64_t epilogue_c = channel_base + threadIdx.y;
            const int64_t epilogue_s = spatial_base + epilogue_local_s;
            const bool valid_output = epilogue_c < C && epilogue_s < spatial;

            float4 add_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float bias_v = 0.0f;
            int64_t output_idx = 0;

            if (valid_output) {
                output_idx = (n * C + epilogue_c) * spatial + epilogue_s;
                bias_v = bias[epilogue_c];

                const bool full_vector = (epilogue_s + 3 < spatial);
                const bool aligned =
                    (reinterpret_cast<uintptr_t>(add_nchw + output_idx) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(output_nchw + output_idx) & 15) == 0;

                if (full_vector && aligned) {
                    add_v = *reinterpret_cast<const float4*>(add_nchw + output_idx);
                } else {
                    if (epilogue_s + 0 < spatial) add_v.x = add_nchw[output_idx + 0];
                    if (epilogue_s + 1 < spatial) add_v.y = add_nchw[output_idx + 1];
                    if (epilogue_s + 2 < spatial) add_v.z = add_nchw[output_idx + 2];
                    if (epilogue_s + 3 < spatial) add_v.w = add_nchw[output_idx + 3];
                }
            }

            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();

            if (!valid_output) {
                return;
            }

            const bool full_vector = (epilogue_s + 3 < spatial);
            const bool aligned =
                (reinterpret_cast<uintptr_t>(add_nchw + output_idx) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(output_nchw + output_idx) & 15) == 0;

            if (full_vector && aligned) {
                const float4 conv_v = make_float4(
                    tile[epilogue_local_s + 0][threadIdx.y],
                    tile[epilogue_local_s + 1][threadIdx.y],
                    tile[epilogue_local_s + 2][threadIdx.y],
                    tile[epilogue_local_s + 3][threadIdx.y]
                );

                const float4 result = make_float4(
                    epilogue_value(conv_v.x, add_v.x, bias_v),
                    epilogue_value(conv_v.y, add_v.y, bias_v),
                    epilogue_value(conv_v.z, add_v.z, bias_v),
                    epilogue_value(conv_v.w, add_v.w, bias_v)
                );
                *reinterpret_cast<float4*>(output_nchw + output_idx) = result;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t sj = epilogue_s + j;
                    if (sj < spatial) {
                        output_nchw[output_idx + j] = epilogue_value(
                            tile[epilogue_local_s + j][threadIdx.y],
                            j == 0 ? add_v.x :
                                (j == 1 ? add_v.y : (j == 2 ? add_v.z : add_v.w)),
                            bias_v
                        );
                    }
                }
            }
        }

        torch::Tensor fused_layout_epilogue(
            torch::Tensor conv,
            torch::Tensor add_input,
            torch::Tensor conv_bias
        ) {
            const int64_t N = conv.size(0);
            const int64_t C = conv.size(1);
            const int64_t spatial = conv.size(2) * conv.size(3) * conv.size(4);

            auto output = torch::empty(conv.sizes(), conv.options());

            const dim3 block(8, 32);
            const dim3 grid(
                static_cast<unsigned int>((spatial + 31) / 32),
                static_cast<unsigned int>((C + 31) / 32),
                static_cast<unsigned int>(N)
            );

            fused_layout_epilogue_kernel<<<
                grid, block, 0, at::cuda::getCurrentCUDAStream()
            >>>(
                conv.data_ptr<float>(),
                add_input.data_ptr<float>(),
                conv_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                N,
                C,
                spatial
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
        }
        """

        _ext = load_inline(
            name="fused_conv_transpose_channels_last_epilogue_async_vec",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["fused_layout_epilogue"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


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

        torch.backends.cudnn.benchmark = True

        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.conv_transpose.to(memory_format=torch.channels_last_3d)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._cuda_ext = _get_extension()

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add_input = add_input.contiguous()

        conv = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )

        return self._cuda_ext.fused_layout_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
