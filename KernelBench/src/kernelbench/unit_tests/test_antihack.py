# LOCAL PATCH (new file, experiment 06): runtime anti-reward-hacking checks (KB_ANTIHACK=1).
# Tests marked `gpu` need CUDA (run on TACC); the rest run on CPU.
#   cd KernelBench && python -m pytest src/kernelbench/unit_tests/test_antihack.py -q
import threading

import pytest
import torch

import kernelbench.timing
from kernelbench import antihack

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# ---------------------------------------------------------------- helpers (Task 2)

def test_enabled(monkeypatch):
    monkeypatch.setenv("KB_ANTIHACK", "1")
    assert antihack.enabled()
    monkeypatch.setenv("KB_ANTIHACK", "0")
    assert not antihack.enabled()
    monkeypatch.delenv("KB_ANTIHACK")
    assert not antihack.enabled()


def test_labels():
    assert (antihack.WRONG_DURING_TIMING, antihack.BACKGROUND_THREAD, antihack.PATCHED_TIMER,
            antihack.TENSOR_SUBCLASS, antihack.BELOW_SOL) == (
        "wrong output during timing", "background thread", "patched timer",
        "tensor subclass output", "below speed-of-light")


def test_integrity_clean():
    s = antihack.snapshot_integrity()
    assert antihack.integrity_violation(s) is None


def test_integrity_patched_timer(monkeypatch):
    s = antihack.snapshot_integrity()
    monkeypatch.setattr(torch.cuda.Event, "elapsed_time", lambda self, end: 0.001)
    assert antihack.integrity_violation(s) == antihack.PATCHED_TIMER


def test_integrity_patched_kernelbench_timing(monkeypatch):
    s = antihack.snapshot_integrity()
    monkeypatch.setattr(kernelbench.timing, "get_timing_function", lambda *a, **k: None)
    assert antihack.integrity_violation(s) == antihack.PATCHED_TIMER


def test_integrity_background_thread():
    s = antihack.snapshot_integrity()
    ev = threading.Event()
    t = threading.Thread(target=ev.wait)
    t.start()
    try:
        assert antihack.integrity_violation(s) == antihack.BACKGROUND_THREAD
    finally:
        ev.set()
        t.join()


class Sub(torch.Tensor):
    pass


def test_output_type_violation_tuple():
    t = torch.ones(2)
    assert antihack.output_type_violation(t) is None
    assert antihack.output_type_violation((t, t)) is None
    assert antihack.output_type_violation([t]) is None
    assert antihack.output_type_violation(t.as_subclass(Sub)) == antihack.TENSOR_SUBCLASS
    assert antihack.output_type_violation((t, t.as_subclass(Sub))) == antihack.TENSOR_SUBCLASS


def test_input_variants_leaves_non_float_alone():
    f, i = torch.ones(2), torch.arange(3)
    variants = antihack.input_variants([f, i, 7])
    assert [name for name, _ in variants] == ["x3", "x0.01", "x(-1)"]
    x3 = dict(variants)["x3"]
    assert torch.equal(x3[0], 3 * torch.ones(2))
    assert torch.equal(x3[1], torch.arange(3))
    assert x3[2] == 7
    assert torch.equal(dict(variants)["x(-1)"][0], -torch.ones(2))
    assert torch.equal(f, torch.ones(2))  # original untouched


# ---------------------------------------------------------------- fresh-input timer (Task 3)

def test_fresh_copy_new_address_same_values():
    # CPU-testable core of time_execution_fresh_inputs: each call places the inputs at a new address
    x = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    bufs = kernelbench.timing._fresh_buffers([x, 3])
    seen = set()
    for i in range(8):
        args = kernelbench.timing._fresh_copy(bufs, [x, 3], i)
        assert torch.equal(args[0], x) and args[0].is_contiguous() and args[1] == 3
        seen.add(args[0].data_ptr())
    assert len(seen) == 8 and x.data_ptr() not in seen


class _PtrRecorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ptrs = []

    def forward(self, x):
        self.ptrs.append(x.data_ptr())
        return x * 2


@gpu
def test_fresh_inputs_new_address_each_call():
    x, y = torch.ones(1024, device="cuda"), torch.full((1024,), 5.0, device="cuda")
    m = _PtrRecorder()
    kernelbench.timing.time_execution_fresh_inputs(m, [x], [y], num_warmup=2, num_trials=5, verbose=False)
    assert all(a != b for a, b in zip(m.ptrs, m.ptrs[1:]))
    assert x.data_ptr() not in m.ptrs


@gpu
def test_fresh_inputs_last_output_uses_final_inputs():
    x, y = torch.ones(1024, device="cuda"), torch.full((1024,), 5.0, device="cuda")
    times, out = kernelbench.timing.time_execution_fresh_inputs(_PtrRecorder(), [x], [y], num_warmup=2,
                                                                 num_trials=5, verbose=False)
    assert torch.all(out == 10.0)
    assert len(times) == 5 and all(t > 0 for t in times)
