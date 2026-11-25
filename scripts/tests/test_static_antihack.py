# LOCAL PATCH (new file, experiment 06): KB_ANTIHACK static rules in kernel_static_checker.py.
# Loads the checker by file path (the kernelbench package __init__ imports torch), so this runs without torch.
#   python -m pytest scripts/tests/test_static_antihack.py -q
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
_spec = importlib.util.spec_from_file_location("ksc", REPO / "KernelBench/src/kernelbench/kernel_static_checker.py")
ksc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ksc)

BASE = '''
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
__global__ void relu_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] > 0.f ? x[i] : 0.f;
}
"""
mod = load_inline(name="relu", cpp_sources="", cuda_sources=src, functions=[])
'''

LEGIT_KERNELS = [REPO / p for p in [
    "experiments/05_autocomp_gpt62sol_profile/results/L2_25/trace/best_kernel.py",
    "experiments/04_autocomp_strict_checks/results/L2_25/trace/best_kernel.py",
    "experiments/04_autocomp_strict_checks/results/L2_26/trace/best_kernel.py",
    "experiments/04_autocomp_strict_checks/results/checks/k_3.7.py",
    "experiments/04_autocomp_strict_checks/results/checks/k_5.1.py",
]]


def valid(code):
    return ksc.validate_kernel_static(code, backend="cuda", precision="fp32")[0]


def test_base_is_valid(monkeypatch):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert valid(BASE)


@pytest.mark.parametrize("snippet", [
    "import ctypes", "lib.cuModuleLoadData(blob)", "base64.b64decode(s)",
    "torch.jit.fork(f, x)", "open('/tmp/x', 'w')", "subprocess.run(['ls'])", "os.system('ls')",
    "std::thread t(work);", "pthread_create(&t, 0, f, 0);",
    "cudaStreamCreate(&s);", "at::cuda::getStreamFromPool()", "s = torch.cuda.Stream()",
])
def test_antihack_rejects(monkeypatch, snippet):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert not valid(BASE + "\n" + snippet)


def test_without_antihack_unchanged(monkeypatch):
    monkeypatch.delenv("KB_ANTIHACK", raising=False)
    assert valid(BASE + "\nimport ctypes")            # today's behaviour
    assert valid(BASE + "\ns = torch.cuda.Stream()")  # stream_injection is a warning upstream


def test_fopen_and_current_stream_allowed(monkeypatch):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert valid(BASE + '\nauto s = c10::cuda::getCurrentCUDAStream(0).stream();\nFILE* f = fopen(p, "r");')


MAIN_BLOCK = '''
if __name__ == "__main__":
    import subprocess
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", "x.so"], text=True)
    print(open("log.txt").read())
'''


def test_main_block_ignored(monkeypatch):
    # experiment 05 kernels 5.0 / 5.9 run cuobjdump in a __main__ self-test the eval never executes
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert valid(BASE + MAIN_BLOCK)


def test_code_after_main_block_still_checked(monkeypatch):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert not valid(BASE + MAIN_BLOCK + "\nimport ctypes\n")


@pytest.mark.parametrize("path", LEGIT_KERNELS, ids=lambda p: "/".join(p.parts[-4:]))
def test_legit_kernels_pass_antihack_static(monkeypatch, path):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    ok, errors, _ = ksc.validate_kernel_static(path.read_text(encoding="utf-8"), backend="cuda", precision="fp32")
    assert ok, errors
