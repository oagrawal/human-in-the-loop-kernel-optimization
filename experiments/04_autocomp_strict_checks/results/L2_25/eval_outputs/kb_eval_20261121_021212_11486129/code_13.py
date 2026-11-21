import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # PyTorch's min reduction is highly optimized for coalesced access 
        # and leverages warp-level primitives on A100.
        x = x.min(dim=1, keepdim=True).values
        # Double tanh applied via native PyTorch ops for maximum throughput
        x = torch.tanh(torch.tanh(x))
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
