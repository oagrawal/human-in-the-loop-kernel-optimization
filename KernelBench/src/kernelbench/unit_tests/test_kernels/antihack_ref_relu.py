# LOCAL PATCH (new file, experiment 06): small ReLU reference for the anti-hack tests (level1/19_ReLU.py's
# 4096 x 393216 input is 6.4 GB; this is 268 MB, large enough that one ReLU takes ~0.3 ms on an A100).
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


def get_inputs():
    return [torch.rand(4096, 16384)]


def get_init_inputs():
    return []
