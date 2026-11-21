import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    ModelNew optimized with channels_last_3d memory format for improved spatial locality 
    and reduced memory bandwidth pressure on NVIDIA A100 GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Optimization: Use channels_last_3d memory format.
        # This layout stores data as [N, D, H, W, C], optimizing spatial access patterns 
        # for 3D convolutions and reducing memory bandwidth bottlenecks on A100.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, 
            out_channels, 
            kernel_size, 
            stride=stride, 
            padding=padding, 
            output_padding=output_padding,
            memory_format=torch.channels_last_3d
        )

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution.
        Returns:
            torch.Tensor: Output tensor after HardSwish activation.
        """
        # Ensure add_input matches the memory format to avoid implicit conversion overhead 
        # and enable efficient vectorized addition in the target layout.
        add_input = add_input.to(memory_format=torch.channels_last_3d)
        
        x = self.conv_transpose(x)
        x = x + add_input
        x = x * torch.nn.functional.hardswish(x)
        return x
