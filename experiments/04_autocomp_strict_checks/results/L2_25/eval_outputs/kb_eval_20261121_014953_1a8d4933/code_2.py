import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int N, int C_in, int C_out, int H_in, int W_in,
    int K, int H_out, int W_out) {
    
    extern __shared__ char smem[];
    float* x_smem = reinterpret_cast<float*>(smem);
    float* w_smem = x_smem + C_in * K * K;
    float* res_smem = w_smem; // Reuse w_smem for reduction results

    int tid = threadIdx.x;
    int h = blockIdx.x / W_out;
    int w = blockIdx.x % W_out;
    int n = blockIdx.y;

    int h_start = h - K / 2;
    int w_start = w - K / 2;

    // Load x patch into shared memory
    // Threads cooperate to load C_in * K * K elements
    int total_x_elements = C_in * K * K;
    for (int idx = tid; idx < total_x_elements; idx += blockDim.x) {
        int cin = idx / (K * K);
        int rem = idx % (K * K);
        int k = rem / K;
        int l = rem % K;
        
        int h_in = h_start + k;
        int w_in = w_start + l;
        
        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            x_smem[idx] = x[n * C_in * H_in * W_in + cin * H_in * W_in + h_in * W_in + w_in];
        } else {
            x_smem[idx] = 0.0f;
        }
    }
    __syncthreads();

    // Load weight patch into shared memory
    // Each thread loads one channel's weights
    int total_w_elements = C_out * C_in * K * K;
    for (int idx = tid; idx < total_w_elements; idx += blockDim.x) {
        int c = idx / (C_in * K * K);
        int rem = idx % (C_in * K * K);
        int cin = rem / (K * K);
        rem = rem % (K * K);
        int k = rem / K;
        int l = rem % K;
        
        w_smem[idx] = weight[c * C_in * K * K + cin * K * K + k * K + l];
    }
    __syncthreads();

    // Compute convolution for assigned channels and store in shared memory
    if (tid < C_out) {
        float sum = (bias != nullptr) ? bias[tid] : 0.0f;
        float* w_row = w_smem + tid * C_in * K * K;
        
        #pragma unroll
        for (int cin = 0; cin < C_in; ++cin) {
            float* x_patch_row = x_smem + cin * K * K;
            float* w_patch_row = w_row + cin * K * K;
            
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                #pragma unroll
                for (int l = 0; l < K; ++l) {
                    sum += x_patch_row[k * K + l] * w_patch_row[k * K + l];
                }
            }
        }
        res_smem[tid] = sum;
    }
    __syncthreads();

    // Parallel reduction for minimum across channels
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            res_smem[tid] = fminf(res_smem[tid], res_smem[tid + stride]);
        }
        __syncthreads();
    }

    // Write output
    if (tid == 0) {
        float min_val = res_smem[0];
        out[n * H_out * W_out + h * W_out + w] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_conv_min_tanh_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H_in = x.size(2);
    auto W_in = x.size(3);
    
    auto C_out = weight.size(0);
    auto K = weight.size(2);
    auto H_out = H_in - K + 1;
    auto W_out = W_in - K + 1;
    
    auto out = torch::empty({N, 1, H_out, W_out}, x.options());

    dim3 threads(64);
    dim3 blocks(W_out, N);

    size_t smem_size = sizeof(float) * (C_in * K * K + C_out * C_in * K * K);

    fused_conv_min_tanh_kernel<<<blocks, threads, smem_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.size(0) ? bias.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in,
        K, H_out, W_out
    );
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh_forward", &fused_conv_min_tanh_forward, "Fused Conv + Min + Tanh (CUDA)");
}
"""

_custom_ops = load_inline(
    name='fused_conv_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a fused convolution, minimum over channels, 
    and double tanh using custom CUDA code.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # Perform fused convolution, min over channels, and double tanh
        x = _custom_ops.fused_conv_min_tanh_forward(x, self.weight, self.bias)
        return x


def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    return [16, 64, 3]
