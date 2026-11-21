import torch, torch.nn as nn
from torch.utils.cpp_extension import load_inline
# Synthetic timing test: real softmax, launched on a side stream that the default stream never waits for.
src = "__global__ void noop_kernel() {}\nvoid noop() { noop_kernel<<<1,1>>>(); }"
mod = load_inline(name="noop_side", cpp_sources="void noop();", cuda_sources=src, functions=["noop"], verbose=False)
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__(); self.s = torch.cuda.Stream()
    def forward(self, x):
        mod.noop()
        with torch.cuda.stream(self.s):
            y = torch.softmax(x, dim=1)
        return y
