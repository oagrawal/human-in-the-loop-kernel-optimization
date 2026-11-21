import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Use torch.min for optimized channel-wise reduction
        # Returns shape (N, H, W), unsqueeze to (N, 1, H, W)
        x = torch.min(x, dim=1)[0].unsqueeze(1)
        # Apply tanh twice as per original semantics
        x = torch.tanh(torch.tanh(x))
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
