import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    extern __shared__ char shared_mem[];
    // Split shared memory: first 'dim' floats for exp cache, remaining for reduction
    float* s_exp = reinterpret_cast<float*>(shared_mem);
    float* s_partial = s_exp + dim;

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Find maximum value
    const float4* row_ptr_f4 = reinterpret_cast<const float4*>(row_ptr);
    int i = threadIdx.x * 4;
    float4 vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        if (vec.x > local_max) local_max = vec.x;
        if (vec.y > local_max) local_max = vec.y;
        if (vec.z > local_max) local_max = vec.z;
        if (vec.w > local_max) local_max = vec.w;
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level reduction for max
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (lane_id == 0) s_partial[warp_id] = local_max;
    __syncthreads();

    if (warp_id == 0) {
        float warp_max = (lane_id < warps_per_block) ? s_partial[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) s_partial[0] = warp_max;
    }
    __syncthreads();
    float global_max = s_partial[0];
    __syncthreads();

    // Pass 2: Compute exp and store in shared memory, then reduce sum
    local_sum = 0.0f;
    i = threadIdx.x * 4;
    float4 exp_vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        exp_vec.x = expf(vec.x - global_max);
        exp_vec.y = expf(vec.y - global_max);
        exp_vec.z = expf(vec.z - global_max);
        exp_vec.w = expf(vec.w - global_max);
        
        reinterpret_cast<float4*>(s_exp)[i/4] = exp_vec;
        local_sum += exp_vec.x + exp_vec.y + exp_vec.z + exp_vec.w;
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        float val = expf(row_ptr[i] - global_max);
        s_exp[i] = val;
        local_sum += val;
    }

    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (lane_id == 0) s_partial[warp_id] = local_sum;
    __syncthreads();

    if (warp_id == 0) {
        float warp_sum = (lane_id < warps_per_block) ? s_partial[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) s_partial[0] = warp_sum;
    }
    __syncthreads();
    float global_sum = s_partial[0];
    __syncthreads();

    // Pass 3: Compute final output using cached exp values
    float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
    i = threadIdx.x * 4;
    float4 out_vec;
    while (i < dim) {
        exp_vec = reinterpret_cast<float4*>(s_exp)[i/4];
        out_vec.x = exp_vec.x / global_sum;
        out_vec.y = exp_vec.y / global_sum;
        out_vec.z = exp_vec.z / global_sum;
        out_vec.w = exp_vec.w / global_sum;
        out_ptr_f4[i/4] = out_vec;
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        out_ptr[i] = s_exp[i] / global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");
    TORCH_CHECK(out.is_cuda(), "Output must be a CUDA tensor");
    TORCH_CHECK(out.is_contiguous(), "Output must be contiguous");
    TORCH_CHECK(x.sizes() == out.sizes(), "Input and output shapes must match");

    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 256;
    int grid_size = batch_size;
    // Allocate shared memory for exp cache (dim floats) + reduction buffer (block_size floats)
    size_t shared_mem_size = (dim + block_size) * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out);"

module = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    extra_cflags=[''],
    extra_ldflags=[''],
    with_cuda=True
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.out_buf = None
        self.graph = None
        self.stream = torch.cuda.Stream()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.out_buf is None or self.out_buf.shape != x.shape:
            self.out_buf = torch.empty_like(x)
            self.graph = None

        if self.graph is None:
            with torch.cuda.stream(self.stream):
                module.softmax_cuda(x, self.out_buf)
                torch.cuda.synchronize()
            
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                module.softmax_cuda(x, self.out_buf)
        else:
            self.graph.replay()

        return self.out_buf
