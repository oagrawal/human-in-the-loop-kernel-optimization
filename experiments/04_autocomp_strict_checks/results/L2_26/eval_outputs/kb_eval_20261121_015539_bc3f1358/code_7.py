import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn

class ModelNew(nn.Module):
    """
    Optimized ModelNew using Tensor Cores via autocast and TF32.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
        # Optimization #6: Enable TF32 for cuDNN to accelerate FP32 operations on A100
        cudnn.allow_tf32 = True

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor.
            add_input (torch.Tensor): Input tensor to be added.
        Returns:
            torch.Tensor: Output tensor after HardSwish activation.
        """
        # Optimization #6: Use autocast to enable Tensor Core operations.
        # BF16 is used for optimal performance and numerical stability on A100.
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            x = self.conv_transpose(x)
            x = x + add_input
            x = x * torch.nn.functional.hardswish(x)
        return x

# Helper functions for context (not part of the class but useful for verification)
batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W), 
            torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
