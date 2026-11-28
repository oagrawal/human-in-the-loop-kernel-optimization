import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = None


def _get_extension():
    global _ext
    if _ext is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor transform_weights_cuda(torch::Tensor weight);
        torch::Tensor transform_input_cuda(torch::Tensor x);
        torch::Tensor finish_cuda(
            torch::Tensor m, torch::Tensor bias,
            int64_t batch, int64_t channels_out,
            int64_t out_h, int64_t out_w,
            int64_t tile_h, int64_t tile_w);

        torch::Tensor transform_weights(torch::Tensor weight) {
            TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kFloat,
                        "weight must be a CUDA float32 tensor");
            TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
            TORCH_CHECK(weight.dim() == 4 &&
                        weight.size(2) == 3 && weight.size(3) == 3,
                        "Winograd path requires 3x3 weights");
            return transform_weights_cuda(weight);
        }

        torch::Tensor transform_input(torch::Tensor x) {
            TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat,
                        "x must be a CUDA float32 tensor");
            TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
            TORCH_CHECK(x.dim() == 4 && x.size(2) >= 3 && x.size(3) >= 3,
                        "x must be NCHW and at least 3x3");
            return transform_input_cuda(x);
        }

        torch::Tensor finish(
            torch::Tensor m, torch::Tensor bias,
            int64_t batch, int64_t channels_out,
            int64_t out_h, int64_t out_w,
            int64_t tile_h, int64_t tile_w) {
            TORCH_CHECK(m.is_cuda() && bias.is_cuda(),
                        "m and bias must be CUDA tensors");
            TORCH_CHECK(m.scalar_type() == at::kFloat &&
                        bias.scalar_type() == at::kFloat,
                        "m and bias must be float32");
            TORCH_CHECK(m.is_contiguous() && bias.is_contiguous(),
                        "m and bias must be contiguous");
            return finish_cuda(m, bias, batch, channels_out,
                               out_h, out_w, tile_h, tile_w);
        }
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>

        __device__ __forceinline__ float gcoef(int a, int r) {
            if (a == 0) return r == 0 ? 1.0f : 0.0f;
            if (a == 1) return 0.5f;
            if (a == 2) return r == 1 ? -0.5f : 0.5f;
            return r == 2 ? 1.0f : 0.0f;
        }

        __device__ __forceinline__ float bcoef(int a, int r) {
            if (a == 0) return r == 0 ? 1.0f : (r == 2 ? -1.0f : 0.0f);
            if (a == 1) return r == 1 || r == 2 ? 1.0f : 0.0f;
            if (a == 2) return r == 1 ? -1.0f : (r == 2 ? 1.0f : 0.0f);
            return r == 1 ? 1.0f : (r == 3 ? -1.0f : 0.0f);
        }

        __device__ __forceinline__ float acoef(int output_index, int i) {
            if (output_index == 0) return i < 3 ? 1.0f : 0.0f;
            if (i == 1) return 1.0f;
            if (i == 2 || i == 3) return -1.0f;
            return 0.0f;
        }

        __global__ void transform_weights_kernel(
            const float* __restrict__ w,
            float* __restrict__ u,
            int cin, int cout)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total = static_cast<int64_t>(16) * cout * cin;
            if (idx >= total) return;

            const int ci = idx % cin;
            const int co = (idx / cin) % cout;
            const int q = idx / (static_cast<int64_t>(cin) * cout);
            const int a = q / 4;
            const int b = q % 4;

            float sum = 0.0f;
            for (int r = 0; r < 3; ++r) {
                for (int s = 0; s < 3; ++s) {
                    const int64_t wi =
                        ((static_cast<int64_t>(co) * cin + ci) * 3 + r) * 3 + s;
                    sum += gcoef(a, r) * w[wi] * gcoef(b, s);
                }
            }
            u[idx] = sum;
        }

        __global__ void transform_input_kernel(
            const float* __restrict__ x,
            float* __restrict__ v,
            int cin, int h, int w,
            int tile_h, int tile_w, int64_t num_tiles)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total = static_cast<int64_t>(16) * cin * num_tiles;
            if (idx >= total) return;

            const int64_t t = idx % num_tiles;
            const int ci = (idx / num_tiles) % cin;
            const int q = idx / (num_tiles * cin);
            const int a = q / 4;
            const int b = q % 4;

            const int tiles_per_image = tile_h * tile_w;
            const int batch_idx = static_cast<int>(t / tiles_per_image);
            const int tile = static_cast<int>(t % tiles_per_image);
            const int iy = (tile / tile_w) * 2;
            const int ix = (tile % tile_w) * 2;

            float sum = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const float ar = bcoef(a, r);
                for (int s = 0; s < 4; ++s) {
                    const float coeff = ar * bcoef(b, s);
                    const int yy = iy + r;
                    const int xx = ix + s;
                    if (coeff != 0.0f && yy < h && xx < w) {
                        const int64_t xi =
                            ((static_cast<int64_t>(batch_idx) * cin + ci) * h
                              + yy) * w + xx;
                        sum += coeff * x[xi];
                    }
                }
            }
            v[idx] = sum;
        }

        __global__ void finish_kernel(
            const float* __restrict__ m,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int batch, int cout, int out_h, int out_w,
            int tile_h, int tile_w, int64_t num_tiles)
        {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t total = static_cast<int64_t>(batch) * out_h * out_w;
            if (idx >= total) return;

            const int ox = idx % out_w;
            const int oy = (idx / out_w) % out_h;
            const int n = idx / (static_cast<int64_t>(out_h) * out_w);

            const int tile = (oy / 2) * tile_w + (ox / 2);
            const int64_t t =
                static_cast<int64_t>(n) * tile_h * tile_w + tile;
            const int local_y = oy & 1;
            const int local_x = ox & 1;

            float best = 0.0f;
            for (int c = 0; c < cout; ++c) {
                float value = 0.0f;
                for (int q = 0; q < 16; ++q) {
                    const int r = q / 4;
                    const int s = q % 4;
                    const float coeff =
                        acoef(local_y, r) * acoef(local_x, s);
                    if (coeff != 0.0f) {
                        const int64_t mi =
                            (static_cast<int64_t>(q) * cout + c) * num_tiles + t;
                        value += coeff * m[mi];
                    }
                }
                value += bias[c];
                best = c == 0 ? value : (value < best ? value : best);
            }

            best = tanhf(best);
            best = tanhf(best);
            out[idx] = best;
        }

        torch::Tensor transform_weights_cuda(torch::Tensor weight) {
            const int cout = static_cast<int>(weight.size(0));
            const int cin = static_cast<int>(weight.size(1));
            auto u = torch::empty({16, cout, cin}, weight.options());

            const int64_t total = static_cast<int64_t>(16) * cout * cin;
            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            transform_weights_kernel<<<blocks, threads, 0,
                at::cuda::getCurrentCUDAStream()>>>(
                    weight.data_ptr<float>(), u.data_ptr<float>(), cin, cout);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return u;
        }

        torch::Tensor transform_input_cuda(torch::Tensor x) {
            const int n = static_cast<int>(x.size(0));
            const int cin = static_cast<int>(x.size(1));
            const int h = static_cast<int>(x.size(2));
            const int w = static_cast<int>(x.size(3));
            const int out_h = h - 2;
            const int out_w = w - 2;
            const int tile_h = (out_h + 1) / 2;
            const int tile_w = (out_w + 1) / 2;
            const int64_t num_tiles =
                static_cast<int64_t>(n) * tile_h * tile_w;

            auto v = torch::empty({16, cin, num_tiles}, x.options());
            const int64_t total = static_cast<int64_t>(16) * cin * num_tiles;
            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            transform_input_kernel<<<blocks, threads, 0,
                at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<float>(), v.data_ptr<float>(), cin, h, w,
                    tile_h, tile_w, num_tiles);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return v;
        }

        torch::Tensor finish_cuda(
            torch::Tensor m, torch::Tensor bias,
            int64_t batch, int64_t channels_out,
            int64_t out_h, int64_t out_w,
            int64_t tile_h, int64_t tile_w)
        {
            auto out = torch::empty(
                {batch, 1, out_h, out_w}, m.options());
            const int64_t num_tiles = batch * tile_h * tile_w;
            const int64_t total = batch * out_h * out_w;
            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            finish_kernel<<<blocks, threads, 0,
                at::cuda::getCurrentCUDAStream()>>>(
                    m.data_ptr<float>(), bias.data_ptr<float>(),
                    out.data_ptr<float>(),
                    static_cast<int>(batch), static_cast<int>(channels_out),
                    static_cast<int>(out_h), static_cast<int>(out_w),
                    static_cast<int>(tile_h), static_cast<int>(tile_w),
                    num_tiles);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _ext = load_inline(
            name="winograd_f2x2_postprocess_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["transform_weights", "transform_input", "finish"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        ks = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        if ks != (3, 3):
            raise ValueError("ModelNew Winograd implementation requires a 3x3 kernel")
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        weight = self.conv.weight.contiguous()
        bias = self.conv.bias.contiguous()

        ext = _get_extension()
        u = ext.transform_weights(weight)
        v = ext.transform_input(x)
        m = torch.bmm(u, v)

        batch, _, h, w = x.shape
        out_h, out_w = h - 2, w - 2
        tile_h, tile_w = (out_h + 1) // 2, (out_w + 1) // 2
        return ext.finish(
            m, bias, batch, self.conv.out_channels,
            out_h, out_w, tile_h, tile_w
        )
