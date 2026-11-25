# Tests for scripts/sol_bound.py. sol_time_ms needs nothing; count_problem needs torch (CPU is enough: it runs the
# reference on the meta device). measure_peaks needs CUDA (TACC).
#   python -m pytest scripts/tests/test_sol_bound.py -q
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sol_bound", REPO / "scripts/sol_bound.py")
sol_bound = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sol_bound)


def test_sol_time_ms_l2_25():
    peaks = {"dense_tflops": 312.0, "dram_gbps": 1555.0}
    # compute-bound: 152.2e9 / 312e12 = 0.488 ms > 570e6 / 1555e9 = 0.367 ms
    assert abs(sol_bound.sol_time_ms(152.2e9, 570e6, peaks) - 0.4878) < 0.01


def test_sol_time_ms_memory_bound():
    peaks = {"dense_tflops": 312.0, "dram_gbps": 1555.0}
    assert abs(sol_bound.sol_time_ms(0.0, 1555e6, peaks) - 1.0) < 1e-9


def test_count_problem_l2_25():
    pytest.importorskip("torch")
    c = sol_bound.count_problem(str(REPO / "KernelBench/KernelBench/level2/25_Conv2d_Min_Tanh_Tanh.py"))
    flops = 2 * 128 * 64 * 254 * 254 * 16 * 3 * 3
    nbytes = (128 * 16 * 256 * 256 + 128 * 254 * 254 + 64 * 16 * 9 + 64) * 4
    assert abs(c["flops"] - flops) / flops < 0.01
    assert abs(c["bytes"] - nbytes) / nbytes < 0.01


def test_count_problem_elementwise_is_memory_only():
    pytest.importorskip("torch")
    c = sol_bound.count_problem(str(REPO / "KernelBench/KernelBench/level1/19_ReLU.py"))
    assert c["flops"] == 0
    assert c["bytes"] == 2 * 4096 * 393216 * 4
