import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(input_ptr, output_ptr, N, D, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start = row_idx * D
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < D
    
    # Single global memory load with masking for safe vectorized access
    row = tl.load(input_ptr + row_start + offsets, mask=mask, other=-float('inf'))
    
    # Triton's tl.softmax handles numerical stability (row-wise max subtraction)
    # and normalization internally using compiler-optimized shared memory reductions.
    result = tl.softmax(row, axis=0)
    
    # Single global memory store
    tl.store(output_ptr + row_start + offsets, result, mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        # Block size of 256 aligns well with A100 warp size and memory coalescing
        self.block_size = 256
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure contiguous layout for optimal memory access patterns
        if not x.is_contiguous():
            x = x.contiguous()
            
        # Ensure tensor is on CUDA
        if not x.is_cuda:
            x = x.cuda()
            
        N, D = x.shape
        output = torch.empty_like(x)
        
        # Launch one block per row
        grid = (N,)
        softmax_kernel[grid](x, output, N, D, self.block_size)
        
        return output
