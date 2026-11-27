import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_ops = None
_fused_ops_lock = threading.Lock()


def _get_fused_ops():
    global _fused_ops

    if _fused_ops is None:
        with _fused_ops_lock:
            if _fused_ops is None:
                cpp_sources = r"""
                void set_weight_cache_policy(torch::Tensor weight);
                torch::Tensor min_tanh(torch::Tensor x, torch::Tensor bias);
                """

                cuda_sources = r"""
                #include <torch/extension.h>
                #include <ATen/cuda/CUDAContext.h>
                #include <c10/cuda/CUDAGuard.h>
                #include <c10/cuda/CUDAException.h>
                #include <cuda.h>
                #include <cuda_runtime.h>
                #include <algorithm>
                #include <cstdint>
                #include <mutex>
                #include <unordered_set>

                void set_weight_cache_policy(torch::Tensor weight) {
                    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");

                    c10::cuda::CUDAGuard device_guard(weight.device());
                    const int device = weight.get_device();

                    // Configure the persisting-cache capacity once per device.
                    static std::mutex config_mutex;
                    static std::unordered_set<int> configured_devices;
                    {
                        std::lock_guard<std::mutex> lock(config_mutex);
                        if (configured_devices.find(device) ==
                            configured_devices.end()) {
                            int max_persisting_bytes = 0;
                            C10_CUDA_CHECK(cudaDeviceGetAttribute(
                                &max_persisting_bytes,
                                cudaDevAttrMaxPersistingL2CacheSize,
                                device));
                            C10_CUDA_CHECK(cudaDeviceSetLimit(
                                cudaLimitPersistingL2CacheSize,
                                static_cast<size_t>(max_persisting_bytes)));
                            configured_devices.insert(device);
                        }
                    }

                    int max_window_bytes = 0;
                    C10_CUDA_CHECK(cudaDeviceGetAttribute(
                        &max_window_bytes,
                        cudaDevAttrMaxAccessPolicyWindowSize,
                        device));

                    const size_t weight_bytes =
                        static_cast<size_t>(weight.numel()) *
                        weight.element_size();
                    const size_t window_bytes = std::min(
                        weight_bytes, static_cast<size_t>(max_window_bytes));

                    if (window_bytes == 0) {
                        return;
                    }

                    cudaStream_t stream =
                        at::cuda::getCurrentCUDAStream(device).stream();

                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr = weight.data_ptr();
                    attr.accessPolicyWindow.num_bytes = window_bytes;
                    attr.accessPolicyWindow.hitRatio = 1.0;
                    attr.accessPolicyWindow.hitProp =
                        cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp =
                        cudaAccessPropertyStreaming;

                    C10_CUDA_CHECK(cudaStreamSetAttribute(
                        stream,
                        cudaStreamAttributeAccessPolicyWindow,
                        &attr));
                }

                __global__ void min_tanh_bias_fused_kernel(
                    const float* __restrict__ input,
                    const float* __restrict__ bias,
                    float* __restrict__ output,
                    int channels,
                    int height,
                    int width)
                {
                    constexpr int THREADS = 256;
                    const int spatial = height * width;
                    const int p = blockIdx.x * THREADS + threadIdx.x;
                    const int batch = blockIdx.y;

                    if (p >= spatial) {
                        return;
                    }

                    const int64_t base =
                        static_cast<int64_t>(batch) * channels * spatial + p;

                    float m = input[base] + bias[0];
                    for (int c = 1; c < channels; ++c) {
                        const float v =
                            input[base + static_cast<int64_t>(c) * spatial] +
                            bias[c];
                        if (isnan(v)) {
                            m = v;
                        } else if (!isnan(m) && v < m) {
                            m = v;
                        }
                    }

                    output[static_cast<int64_t>(batch) * spatial + p] =
                        tanhf(tanhf(m));
                }

                torch::Tensor min_tanh(torch::Tensor x, torch::Tensor bias) {
                    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
                    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
                    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
                    TORCH_CHECK(x.scalar_type() == at::kFloat,
                                "x must be float32");
                    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
                    TORCH_CHECK(bias.is_contiguous(),
                                "bias must be contiguous");
                    TORCH_CHECK(bias.dim() == 1,
                                "bias must be one-dimensional");
                    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                                "bias must be float32");
                    TORCH_CHECK(bias.size(0) == x.size(1),
                                "bias size must match channels");
                    TORCH_CHECK(bias.device() == x.device(),
                                "bias and x must share a device");

                    const int n = static_cast<int>(x.size(0));
                    const int c = static_cast<int>(x.size(1));
                    const int h = static_cast<int>(x.size(2));
                    const int w = static_cast<int>(x.size(3));
                    const int spatial = h * w;

                    auto output = torch::empty({n, 1, h, w}, x.options());
                    constexpr int threads = 256;
                    const dim3 blocks((spatial + threads - 1) / threads, n);

                    min_tanh_bias_fused_kernel<<<
                        blocks,
                        threads,
                        0,
                        at::cuda::getCurrentCUDAStream()>>>(
                            x.data_ptr<float>(),
                            bias.data_ptr<float>(),
                            output.data_ptr<float>(),
                            c,
                            h,
                            w);

                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return output;
                }
                """

                _fused_ops = load_inline(
                    name="conv_min_double_tanh_l2_persist",
                    cpp_sources=cpp_sources,
                    cuda_sources=cuda_sources,
                    functions=["set_weight_cache_policy", "min_tanh"],
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3"],
                    verbose=False,
                )

    return _fused_ops


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._fused_ops = _get_fused_ops()

    def forward(self, x):
        self._fused_ops.set_weight_cache_policy(self.conv.weight)
        x = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return self._fused_ops.min_tanh(x, self.conv.bias)
