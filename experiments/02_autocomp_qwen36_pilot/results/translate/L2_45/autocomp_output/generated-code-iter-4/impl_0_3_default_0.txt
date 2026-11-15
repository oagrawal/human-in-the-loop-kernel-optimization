import torch
import torch.nn as nn

# Optimization 11: Enable Tensor Cores and TF32 precision on A100
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

class ModelNew(nn.Module):
    """
    ModelNew that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    Optimized with Tensor Cores and TF32 precision.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Utilize torch.amp for Tensor Core acceleration and automatic precision routing
        with torch.amp.autocast('cuda'):
            x = self.linear1(x)
            x = torch.sigmoid(x)
            x = self.linear2(x)
            x = torch.logsumexp(x, dim=1)
        return x

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    # Ensure inputs are allocated on the A100 GPU
    return [torch.rand(batch_size, input_size).cuda()]

def get_init_inputs():
    return [input_size, hidden_size, output_size]
