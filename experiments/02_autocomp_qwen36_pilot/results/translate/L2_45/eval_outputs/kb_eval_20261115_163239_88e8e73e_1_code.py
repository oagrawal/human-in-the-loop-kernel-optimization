import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    ModelNew that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    Optimized using CUDA graph capture for reduced latency.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        
        # Graph capture state
        self.graph = None
        self.static_input = None
        self.static_output = None
        self.is_captured = False
        self.device = torch.device('cuda')
        
        # Move model to GPU
        self.linear1.to(self.device)
        self.linear2.to(self.device)

    def _forward_pass(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        x = torch.logsumexp(x, dim=1)
        return x

    def forward(self, x):
        if not self.is_captured:
            # Ensure input is on the correct device
            x = x.to(self.device)
            
            # Warmup to stabilize cuBLAS and other libraries
            with torch.no_grad():
                for _ in range(10):
                    _ = self._forward_pass(x)
            
            # Capture the graph
            self.static_input = x.clone()
            self.graph = torch.cuda.CUDAGraph()
            
            with torch.cuda.graph(self.graph):
                self.static_output = self._forward_pass(self.static_input)
            
            self.is_captured = True
            
            # Replay the graph for the current input
            self.static_input.copy_(x)
            self.graph.replay()
            return self.static_output
        else:
            # Replay the graph with updated input
            self.static_input.copy_(x)
            self.graph.replay()
            return self.static_output

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]
