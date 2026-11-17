import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use ATen's optimized softmax function
        # This leverages highly tuned kernels for A100 and other GPUs
        return torch.softmax(x, dim=-1)
