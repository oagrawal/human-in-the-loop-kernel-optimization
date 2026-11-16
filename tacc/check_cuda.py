"""Smoke test for envs/kb on a TACC GPU node: torch sees the GPU and can build + run a load_inline CUDA kernel.
Run via tacc/check.sh (inside the CUDA image)."""
import torch
from torch.utils.cpp_extension import load_inline

print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, available={torch.cuda.is_available()}")
assert torch.cuda.is_available(), "torch cannot see a GPU (driver too old for CUDA 13? see tacc/README.md)"
print(f"device: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")

cuda_src = r"""
__global__ void add_one(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] + 1.0f;
}
torch::Tensor add_one_cuda(torch::Tensor x) {
  auto y = torch::empty_like(x);
  int n = x.numel();
  add_one<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
  return y;
}
"""
mod = load_inline(name="tacc_check_add_one", cpp_sources="torch::Tensor add_one_cuda(torch::Tensor x);",
                  cuda_sources=cuda_src, functions=["add_one_cuda"], verbose=False)
x = torch.randn(1 << 20, device="cuda")
assert torch.equal(mod.add_one_cuda(x), x + 1), "load_inline kernel gave wrong output"
print("load_inline CUDA kernel: built and correct")
