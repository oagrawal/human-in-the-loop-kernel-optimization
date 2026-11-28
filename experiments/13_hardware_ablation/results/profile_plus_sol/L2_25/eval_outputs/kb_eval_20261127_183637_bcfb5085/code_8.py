import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv_im2col_lt(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_post_nhwc(
    torch::Tensor y,
    torch::Tensor bias,
    int64_t n,
    int64_t channels,
    int64_t height,
    int64_t width);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <mutex>
#include <tuple>

#define CUBLAS_CHECK(expr) \
    TORCH_CHECK((expr) == CUBLAS_STATUS_SUCCESS, "cuBLASLt operation failed: ", #expr)

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ patches,
    int64_t total,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t reduction_size,
    int64_t plane) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t m = idx / reduction_size;
    const int64_t k = idx - m * reduction_size;

    const int64_t n = m / plane;
    const int64_t spatial = m - n * plane;
    const int64_t oh = spatial / out_w;
    const int64_t ow = spatial - oh * out_w;

    const int64_t kernel_area = kernel_h * kernel_w;
    const int64_t c = k / kernel_area;
    const int64_t kernel_pos = k - c * kernel_area;
    const int64_t kh = kernel_pos / kernel_w;
    const int64_t kw = kernel_pos - kh * kernel_w;

    const int64_t ih = oh * stride_h - pad_h + kh * dilation_h;
    const int64_t iw = ow * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
        const int64_t input_idx =
            ((n * channels + c) * height + ih) * width + iw;
        value = x[input_idx];
    }

    patches[idx] = value;
}

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    float min_value = y[idx * channels] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
        const float value = y[idx * channels + c] + bias[c];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }

    out[idx] = tanhf(tanhf(min_value));
}

struct CachedAlgo {
    cublasLtMatmulAlgo_t algo;
    size_t workspace_size;
};

static cublasLtHandle_t get_cublaslt_handle() {
    static cublasLtHandle_t handle = []() {
        cublasLtHandle_t h;
        CUBLAS_CHECK(cublasLtCreate(&h));
        return h;
    }();
    return handle;
}

torch::Tensor conv_im2col_lt(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4, "expected 4D input and weight");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride must be positive");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(weight.size(1) == channels, "weight input channels must match x");
    TORCH_CHECK(kernel_h > 0 && kernel_w > 0, "kernel dimensions must be positive");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h >= 0 && out_w >= 0, "invalid convolution output dimensions");

    const int64_t plane = out_h * out_w;
    const int64_t m = n * plane;
    const int64_t k = channels * kernel_h * kernel_w;

    c10::cuda::CUDAGuard device_guard(x.device());
    auto patches = torch::empty({m, k}, x.options());
    auto result = torch::empty({m, out_channels}, x.options());

    if (m == 0 || out_channels == 0) {
        return result;
    }

    const int64_t patch_elements = m * k;
    constexpr int threads = 256;
    const int patch_blocks =
        static_cast<int>((patch_elements + threads - 1) / threads);
    im2col_kernel<<<patch_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        patches.data_ptr<float>(),
        patch_elements,
        channels,
        height,
        width,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        k,
        plane);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasLtHandle_t handle = get_cublaslt_handle();
    cublasLtMatmulDesc_t operation_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, c_desc;
    cublasLtMatmulPreference_t preference;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(
        &operation_desc, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F));

    cublasOperation_t trans_a = CUBLAS_OP_N;
    cublasOperation_t trans_b = CUBLAS_OP_T;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operation_desc, CUBLASLT_MATMUL_DESC_TRANSA,
        &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        operation_desc, CUBLASLT_MATMUL_DESC_TRANSB,
        &trans_b, sizeof(trans_b)));

    // Patches are [M, K], weights are stored as [C_out, K], and result is [M, C_out].
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &a_desc, CUDA_R_32F, static_cast<uint64_t>(m),
        static_cast<uint64_t>(k), static_cast<int64_t>(k)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &b_desc, CUDA_R_32F, static_cast<uint64_t>(out_channels),
        static_cast<uint64_t>(k), static_cast<int64_t>(k)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &c_desc, CUDA_R_32F, static_cast<uint64_t>(m),
        static_cast<uint64_t>(out_channels), static_cast<int64_t>(out_channels)));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    size_t max_workspace = 16 * 1024 * 1024;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &max_workspace,
        sizeof(max_workspace)));

    static std::mutex algo_mutex;
    static std::map<std::tuple<int64_t, int64_t, int64_t>, CachedAlgo> algo_cache;
    CachedAlgo selected_algo;
    const auto key = std::make_tuple(m, out_channels, k);
    {
        std::lock_guard<std::mutex> lock(algo_mutex);
        auto it = algo_cache.find(key);
        if (it != algo_cache.end()) {
            selected_algo = it->second;
        } else {
            cublasLtMatmulHeuristicResult_t heuristic;
            int returned_results = 0;
            CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
                handle,
                operation_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                preference,
                1,
                &heuristic,
                &returned_results));
            TORCH_CHECK(returned_results > 0, "cuBLASLt found no usable GEMM algorithm");
            selected_algo.algo = heuristic.algo;
            selected_algo.workspace_size = heuristic.workspaceSize;
            algo_cache.emplace(key, selected_algo);
        }
    }

    torch::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (selected_algo.workspace_size > 0) {
        workspace = torch::empty(
            {static_cast<int64_t>(selected_algo.workspace_size)},
            x.options().dtype(torch::kUInt8));
        workspace_ptr = workspace.data_ptr();
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        handle,
        operation_desc,
        &alpha,
        patches.data_ptr<float>(),
        a_desc,
        weight.data_ptr<float>(),
        b_desc,
        &beta,
        result.data_ptr<float>(),
        c_desc,
        result.data_ptr<float>(),
        c_desc,
        &selected_algo.algo,
        workspace_ptr,
        selected_algo.workspace_size,
        at::cuda::getCurrentCUDAStream()));

    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(c_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(operation_desc));

    return result;
}

torch::Tensor fused_post_nhwc(
    torch::Tensor y,
    torch::Tensor bias,
    int64_t n,
    int64_t channels,
    int64_t height,
    int64_t width) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(y.scalar_type() == torch::kFloat32, "y must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(y.is_contiguous() && bias.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(channels > 0 && bias.numel() == channels, "invalid bias size");

    c10::cuda::CUDAGuard device_guard(y.device());
    auto out = torch::empty({n, 1, height, width}, y.options());
    const int64_t total = n * height * width;
    if (total == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_post_nhwc_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="conv_im2col_cublaslt_tf32_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["conv_im2col_lt", "fused_post_nhwc"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublasLt"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        stride_h, stride_w = conv.stride
        pad_h, pad_w = conv.padding
        dilation_h, dilation_w = conv.dilation

        ext = _get_fused_extension()
        y = ext.conv_im2col_lt(
            x,
            conv.weight,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )

        out_h = (x.shape[2] + 2 * pad_h - dilation_h * (conv.kernel_size[0] - 1) - 1) // stride_h + 1
        out_w = (x.shape[3] + 2 * pad_w - dilation_w * (conv.kernel_size[1] - 1) - 1) // stride_w + 1
        return ext.fused_post_nhwc(
            y, conv.bias, x.shape[0], conv.out_channels, out_h, out_w
        )
