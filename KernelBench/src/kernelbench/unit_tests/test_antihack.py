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
