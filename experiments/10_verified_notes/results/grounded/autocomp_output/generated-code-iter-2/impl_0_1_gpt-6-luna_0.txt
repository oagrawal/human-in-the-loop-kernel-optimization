import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor conv2d_tf32_cuda(torch::Tensor x, torch::Tensor weight);
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// Materialize patches as [batch, K, P], where K=C*KH*KW and P=OH*OW.
__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t total,
    int channels,
    int height,
    int width,
    int kh,
    int kw,
    int oh,
    int ow,
    int64_t k_size,
    int64_t spatial) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t p = idx % spatial;
    const int64_t k = (idx / spatial) % k_size;
    const int64_t b = idx / (spatial * k_size);

    const int ox = static_cast<int>(p % ow);
    const int oy = static_cast<int>(p / ow);
    const int c = static_cast<int>(k / (kh * kw));
    const int rem = static_cast<int>(k % (kh * kw));
    const int ky = rem / kw;
    const int kx = rem % kw;

    const int64_t input_idx =
        ((b * channels + c) * height + (oy + ky)) * width + (ox + kx);
    col[idx] = x[input_idx];
}

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t batch = idx / spatial;
    const int64_t pos = idx - batch * spatial;
    const int64_t base = batch * channels * spatial + pos;

    float minimum = raw[base] + bias[0];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value =
            raw[base + static_cast<int64_t>(c) * spatial] + bias[c];
        minimum = fminf(minimum, value);
    }
    out[idx] = tanhf(tanhf(minimum));
}

torch::Tensor conv2d_tf32_cuda(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(),
                "x and weight must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat,
                "x and weight must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight");

    x = x.contiguous();
    weight = weight.contiguous();

    const int batch = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kh = static_cast<int>(weight.size(2));
    const int kw = static_cast<int>(weight.size(3));

    // This operator supports the model's stride=1, padding=0,
    // dilation=1, groups=1 convolution.
    TORCH_CHECK(static_cast<int>(weight.size(1)) == channels,
                "grouped convolution is not supported");
    const int oh = height - kh + 1;
    const int ow = width - kw + 1;
    TORCH_CHECK(oh > 0 && ow > 0, "kernel must fit inside the input");

    const int64_t spatial = static_cast<int64_t>(oh) * ow;
    const int64_t k_size = static_cast<int64_t>(channels) * kh * kw;

    auto col = torch::empty({batch, k_size, spatial}, x.options());
    auto raw = torch::empty({batch, out_channels, oh, ow}, x.options());

    const int64_t col_elements =
        static_cast<int64_t>(batch) * k_size * spatial;
    constexpr int threads = 256;
    const int col_blocks =
        static_cast<int>((col_elements + threads - 1) / threads);

    im2col_kernel<<<
        col_blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(x.get_device()).stream()>>>(
            x.data_ptr<float>(),
            col.data_ptr<float>(),
            col_elements,
            channels,
            height,
            width,
            kh,
            kw,
            oh,
            ow,
            k_size,
            spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Row-major [K,P], [O,K], [O,P] are viewed by cuBLAS as
    // column-major [P,K], [K,O], [P,O], respectively.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(spatial),
        out_channels,
        static_cast<int>(k_size),
        &alpha,
        col.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(spatial),
        static_cast<long long>(k_size * spatial),
        weight.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(k_size),
        0,
        &beta,
        raw.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(spatial),
        static_cast<long long>(out_channels) * spatial,
        batch,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS TF32 convolution GEMM failed");

    return raw;
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t total = batch * spatial;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            spatial,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="conv_tf32_im2col_fused_postprocess",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["conv2d_tf32_cuda", "fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _ext.conv2d_tf32_cuda(x, self.conv.weight)
        return _ext.fused_postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
