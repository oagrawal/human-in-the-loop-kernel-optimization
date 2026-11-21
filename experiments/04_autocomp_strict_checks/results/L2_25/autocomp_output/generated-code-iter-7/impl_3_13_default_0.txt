import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized ModelNew that performs a convolution, applies a minimum operation, 
    and double Tanh using PyTorch's optimized operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Use PyTorch's optimized torch.min and tanh operations
        # torch.min reduces over dim=1 (channels) with keepdim=True to match output shape (N, 1, H, W)
        # Double tanh is applied sequentially for numerical equivalence
        x = torch.tanh(torch.tanh(torch.min(x, dim=1, keepdim=True)[0]))
        return x


def get_inputs():
    # randomly generate input tensors based on the model architecture
    return [torch.rand(128, 16, 256, 256).cuda()]


def get_init_inputs():
    # randomly generate tensors required for initialization based on the model architecture
    return [16, 64, 3]
