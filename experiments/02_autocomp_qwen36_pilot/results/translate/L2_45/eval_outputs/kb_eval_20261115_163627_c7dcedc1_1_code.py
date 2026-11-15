import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def fused_forward_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    input_size, hidden_size, output_size,
    stride_x, stride_w1, stride_w2,
    BLOCK_X: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_O: tl.constexpr,
):
    pid = tl.program_id(0)
    x_ptr += pid * stride_x
    
    # Load input vector
    x_idx = tl.arange(0, BLOCK_X)
    x_vec = tl.load(x_ptr + x_idx, mask=x_idx < input_size, other=0.0)
    
    # Load W1 tile and compute hidden layer (Gemm 1)
    w1_idx_i = tl.arange(0, BLOCK_H)[:, None]
    w1_idx_j = tl.arange(0, BLOCK_X)[None, :]
    w1_tile = tl.load(w1_ptr + w1_idx_i * stride_w1 + w1_idx_j, 
                      mask=(w1_idx_i < hidden_size) & (w1_idx_j < input_size),
                      other=0.0)
    
    h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for j in range(BLOCK_X):
        h += x_vec[j] * w1_tile[:, j]
    h += tl.load(b1_ptr)
    
    # Sigmoid activation
    h = tl.sigmoid(h)
    
    # Load W2 tile and compute output layer (Gemm 2)
    w2_idx_i = tl.arange(0, BLOCK_O)[:, None]
    w2_idx_j = tl.arange(0, BLOCK_H)[None, :]
    w2_tile = tl.load(w2_ptr + w2_idx_i * stride_w2 + w2_idx_j,
                      mask=(w2_idx_i < output_size) & (w2_idx_j < hidden_size),
                      other=0.0)
    
    out = tl.zeros((BLOCK_O,), dtype=tl.float32)
    for j in range(BLOCK_H):
        out += h[j] * w2_tile[:, j]
    out += tl.load(b2_ptr)
    
    # LogSumExp over features
    max_val = tl.max(out)
    lse = max_val + tl.log(tl.sum(tl.exp(out - max_val)))
    
    tl.store(out_ptr + pid, lse)

class ModelNew(nn.Module):
    """
    Optimized ModelNew using a single fused Triton kernel.
    Converts the sequential GEMM + Sigmoid + GEMM + LogSumExp pipeline 
    into one highly optimized kernel to minimize global memory traffic,
    eliminate kernel launch overhead, and maximize register usage.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Block sizes tuned to match the fixed dimensions for maximum vectorization
        self.BLOCK_X = 2048
        self.BLOCK_H = 4096
        self.BLOCK_O = 1024

    def forward(self, x):
        bsz = x.shape[0]
        out = torch.empty(bsz, dtype=x.dtype, device=x.device)
        
        grid = (bsz,)
        fused_forward_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            self.input_size, self.hidden_size, self.output_size,
            x.stride(0), self.linear1.weight.stride(0), self.linear2.weight.stride(0),
            self.BLOCK_X, self.BLOCK_H, self.BLOCK_O
        )
        return out
