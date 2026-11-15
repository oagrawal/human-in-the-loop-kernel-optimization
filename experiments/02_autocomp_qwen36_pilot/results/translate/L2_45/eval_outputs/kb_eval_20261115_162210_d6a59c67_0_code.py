import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cpp_source = """
#include <torch/extension.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Declaration of the fused forward function
void fused_forward(torch::Tensor x, torch::Tensor w1, torch::Tensor b1, torch::Tensor w2, torch::Tensor b2, torch::Tensor out);

// PYBIND11 module definition
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_forward", &fused_forward, "Fused forward pass: Linear1 -> Sigmoid -> Linear2 -> LogSumExp");
}
"""

cuda_source = """
#include <cuda_runtime.h>
#include <math.h>
#include <torch/extension.h>

__device__ inline float sigmoid(float x) {
    // Numerically stable sigmoid
    return 1.0f / (1.0f + expf(-fmaxf(fminf(x, 20.0f), -20.0f)));
}

__global__ void fused_forward_kernel(
    const float* x, const float* w1, const float* b1,
    const float* w2, const float* b2, float* out,
    int B, int I, int H, int O) {
    
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int bs = blockDim.x;

    // Dynamic shared memory for current batch input and hidden activations
    extern __shared__ float s_mem[];
    float* s_x = s_mem;
    float* s_h = s_x + I;

    // 1. Load input for this batch into shared memory
    for (int i = tid; i < I; i += bs) {
        s_x[i] = x[b * I + i];
    }
    __syncthreads();

    // 2. Compute hidden = sigmoid(W1 @ x[b] + b1)
    // Each thread computes a chunk of the hidden dimension
    for (int h = tid; h < H; h += bs) {
        float acc = b1[h];
        const float* w1_row = w1 + h * I;
        for (int i = 0; i < I; ++i) {
            acc += w1_row[i] * s_x[i];
        }
        s_h[h] = sigmoid(acc);
    }
    __syncthreads();

    // 3. Compute logsumexp over output features
    // Each thread computes a chunk of the output dimension
    float local_max = -1e20f;
    float local_sum = 0.0f;
    
    for (int o = tid; o < O; o += bs) {
        float val = b2[o];
        const float* w2_row = w2 + o * H;
        for (int h = 0; h < H; ++h) {
            val += w2_row[h] * s_h[h];
        }
        
        float e = expf(val);
        if (e > 0.0f) {
            if (val > local_max) {
                local_max = val;
                local_sum = e;
            } else {
                local_sum += e;
            }
        }
    }

    // 4. Parallel reduction for logsumexp across threads in the block
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = bs / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid]) {
                s_sum[tid] = s_sum[tid] * expf(s_max[tid] - s_max[tid + stride]) + s_sum[tid + stride];
                s_max[tid] = s_max[tid + stride];
            } else {
                s_sum[tid] += s_sum[tid + stride] * expf(s_max[tid + stride] - s_max[tid]);
            }
        }
        __syncthreads();
    }

    // 5. Write final result
    if (tid == 0) {
        out[b] = logf(s_sum[0]) + s_max[0];
    }
}

void fused_forward(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2,
    torch::Tensor out) {
    
    int B = x.size(0);
    int I = x.size(1);
    int H = w1.size(0);
    int O = w2.size(0);
    
    int threads = 256;
    int blocks = B;
    size_t shared_mem_size = (I + H) * sizeof(float);
    
    fused_forward_kernel<<<blocks, threads, shared_mem_size>>>(
        x.data_ptr<float>(), w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), b2.data_ptr<float>(), out.data_ptr<float>(),
        B, I, H, O);
}
"""

# Load the fused kernel module with PYBIND11 binding
backend = load_inline(
    name="fused_model_backend",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=["-arch=sm_80", "-O3"]
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses Linear1 -> Sigmoid -> Linear2 -> LogSumExp
    into a single custom CUDA kernel to maximize memory bandwidth utilization
    and eliminate kernel launch/intermediate allocation overhead.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights and biases
        self.register_parameter('weight1', nn.Parameter(torch.randn(hidden_size, input_size)))
        self.register_parameter('bias1', nn.Parameter(torch.zeros(hidden_size)))
        self.register_parameter('weight2', nn.Parameter(torch.randn(output_size, hidden_size)))
        self.register_parameter('bias2', nn.Parameter(torch.zeros(output_size)))

    def forward(self, x):
        B = x.size(0)
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        
        # Launch fused kernel
        backend.fused_forward(
            x, self.weight1, self.bias1,
            self.weight2, self.bias2, out
        )
        return out
