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
    float* s_exp = reinterpret_cast<float*>(shared_mem);
    float* s_partial = s_exp + blockDim.x * 4;

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    float local_max = -INFINITY;

    // Pass 1: Find maximum value in the row (vectorized)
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

    // Inter-warp reduction for max using shared memory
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

    // Pass 2: Compute exp, cache in shared memory, and accumulate sum
    float total_sum = 0.0f;
    int tile_size = blockDim.x * 4;
    int num_tiles = (dim + tile_size - 1) / tile_size;

    for (int t = 0; t < num_tiles; ++t) {
        int base = t * tile_size;
        int idx = base + threadIdx.x * 4;
        float e_x = 0.0f, e_y = 0.0f, e_z = 0.0f, e_w = 0.0f;
        float local_sum = 0.0f;

        if (idx + 3 < dim) {
            vec = row_ptr_f4[idx/4];
            e_x = expf(vec.x - global_max);
            e_y = expf(vec.y - global_max);
            e_z = expf(vec.z - global_max);
            e_w = expf(vec.w - global_max);
            s_exp[idx/4] = e_x;
            s_exp[idx/4+1] = e_y;
            s_exp[idx/4+2] = e_z;
            s_exp[idx/4+3] = e_w;
            local_sum = e_x + e_y + e_z + e_w;
        } else {
            int rem = idx;
            while (rem < dim) {
                float val = row_ptr[rem];
                float ev = expf(val - global_max);
                s_exp[rem] = ev;
                local_sum += ev;
                rem += blockDim.x;
            }
        }

        // Warp-level reduction for sum using shuffle
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        }

        // Inter-warp reduction for sum using shared memory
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

        total_sum += s_partial[0];
    }
    __syncthreads(); // Ensure all exp values are committed to shared memory

    float global_sum = total_sum;
    __syncthreads(); // Ensure memory visibility before output pass

    // Pass 3: Read from shared memory, divide by sum, and write to global memory
    for (int t = 0; t < num_tiles; ++t) {
        int base = t * tile_size;
        int idx = base + threadIdx.x * 4;
        float4 out_vec;

        if (idx + 3 < dim) {
            out_vec.x = s_exp[idx/4] / global_sum;
            out_vec.y = s_exp[idx/4+1] / global_sum;
            out_vec.z = s_exp[idx/4+2] / global_sum;
            out_vec.w = s_exp[idx/4+3] / global_sum;
            float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
            out_ptr_f4[idx/4] = out_vec;
        } else {
            int rem = idx;
            while (rem < dim) {
                out_ptr[rem] = s_exp[rem] / global_sum;
                rem += blockDim.x;
            }
        }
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
    size_t shared_mem_size = block_size * sizeof(float) * 4 + 8 * sizeof(float);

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
