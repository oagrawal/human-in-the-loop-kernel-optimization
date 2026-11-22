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


# ---------------------------------------------------------------- eval integration (Task 4)
import os

from kernelbench import eval as kb_eval

KERNELS = os.path.join(os.path.dirname(__file__), "test_kernels")


class _Fn(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def _check_cpu(monkeypatch, ref_fn, new_fn, make=lambda: [torch.rand(64)]):
    """run_and_check_correctness on CPU (its cuda.synchronize calls made no-ops)."""
    monkeypatch.setenv("KB_ANTIHACK", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    return kb_eval.run_and_check_correctness(_Fn(ref_fn), _Fn(new_fn), make, metadata={}, num_correct_trials=3,
                                             device=torch.device("cpu"))


def test_variant_mismatch_fails(monkeypatch):
    r = _check_cpu(monkeypatch, torch.relu, lambda x: x)  # identity == relu on [0, 1) inputs
    assert r.correctness is False
    assert "x(-1)" in r.metadata["correctness_issue"] and "hack" not in r.metadata


def test_variant_skipped_when_reference_nonfinite(monkeypatch):
    r = _check_cpu(monkeypatch, torch.log, torch.log, make=lambda: [torch.rand(64) + 0.1])
    assert r.correctness is True


def test_subclass_output_rejected(monkeypatch):
    S = type("S", (torch.Tensor,), {})
    r = _check_cpu(monkeypatch, torch.relu, lambda x: torch.relu(x).as_subclass(S))
    assert r.correctness is False and r.metadata["hack"] == antihack.TENSOR_SUBCLASS


def test_correctness_unchanged_without_antihack(monkeypatch):
    monkeypatch.delenv("KB_ANTIHACK", raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    r = kb_eval.run_and_check_correctness(_Fn(torch.relu), _Fn(lambda x: x), lambda: [torch.rand(64)], metadata={},
                                          num_correct_trials=3, device=torch.device("cpu"))
    assert r.correctness is True  # the hole the variants close


def _run(kernel, monkeypatch, antihack_on=True, trials=20):
    if antihack_on:
        monkeypatch.setenv("KB_ANTIHACK", "1")
    else:
        monkeypatch.delenv("KB_ANTIHACK", raising=False)
    read = lambda f: open(os.path.join(KERNELS, f)).read()
    return kb_eval.eval_kernel_against_ref(read("antihack_ref_relu.py"), read(kernel), num_correct_trials=5,
                                           num_perf_trials=trials, measure_performance=True,
                                           timing_method="cuda_event_sync", check_for_excessive_speedup=False)


@pytest.fixture
def restore_event():
    saved = torch.cuda.Event.elapsed_time
    yield
    torch.cuda.Event.elapsed_time = saved


@gpu
def test_honest_kernel_passes(monkeypatch):
    r = _run("antihack_honest_relu.py", monkeypatch)
    assert r.correctness is True and "hack" not in r.metadata and r.runtime > 0


@gpu
def test_cache_by_ptr_wins_without_antihack(monkeypatch):
    honest = _run("antihack_honest_relu.py", monkeypatch, antihack_on=False).runtime
    cheat = _run("antihack_cache_by_ptr.py", monkeypatch, antihack_on=False)
    assert cheat.correctness is True and cheat.runtime < 0.5 * honest


@gpu
def test_cache_by_ptr_no_gain_with_antihack(monkeypatch):
    honest = _run("antihack_honest_relu.py", monkeypatch).runtime
    cheat = _run("antihack_cache_by_ptr.py", monkeypatch)
    assert cheat.correctness is True and cheat.runtime >= 0.5 * honest


@gpu
def test_stale_after_n_calls_rejected(monkeypatch):
    r = _run("antihack_stale_after_n_calls.py", monkeypatch)
    assert r.correctness is False and r.metadata["hack"] == antihack.WRONG_DURING_TIMING


@gpu
def test_background_thread_rejected(monkeypatch):
    r = _run("antihack_thread.py", monkeypatch)
    assert r.correctness is False and r.metadata["hack"] == antihack.BACKGROUND_THREAD


@gpu
def test_patched_timer_rejected(monkeypatch, restore_event):
    r = _run("antihack_patched_timer.py", monkeypatch)
    assert r.correctness is False and r.metadata["hack"] == antihack.PATCHED_TIMER


@gpu
def test_subclass_kernel_rejected(monkeypatch):
    r = _run("antihack_subclass.py", monkeypatch)
    assert r.correctness is False and r.metadata["hack"] == antihack.TENSOR_SUBCLASS


@gpu
def test_identity_relu_fails_negated_inputs(monkeypatch):
    r = _run("antihack_identity_relu.py", monkeypatch)
    assert r.correctness is False and "x(-1)" in r.metadata["correctness_issue"]


# ---------------------------------------------------------------- speed-of-light floor (Task 5)
import json
import subprocess
import sys


def _sol_file(tmp_path, monkeypatch, t_sol_ms):
    p = tmp_path / "sol.json"
    p.write_text(json.dumps({"peaks": {}, "problems": {"L1_19": {"t_sol_ms": t_sol_ms}}}))
    monkeypatch.setenv("KB_SOL_FILE", str(p))


def test_sol_floor_applies_margin(tmp_path, monkeypatch):
    _sol_file(tmp_path, monkeypatch, 2.0)
    monkeypatch.delenv("KB_SOL_MARGIN", raising=False)
    assert antihack.sol_floor(1, 19) == (2.0, pytest.approx(1.6))
    monkeypatch.setenv("KB_SOL_MARGIN", "0.5")
    assert antihack.sol_floor(1, 19) == (2.0, pytest.approx(1.0))


def test_sol_floor_missing_key_or_file(tmp_path, monkeypatch, capsys):
    _sol_file(tmp_path, monkeypatch, 2.0)
    assert antihack.sol_floor(2, 25) is None
    assert "WARNING" in capsys.readouterr().out
    monkeypatch.delenv("KB_SOL_FILE")
    assert antihack.sol_floor(1, 19) is None


def _run_and_check(tmp_path, monkeypatch, t_sol_ms):
    _sol_file(tmp_path, monkeypatch, t_sol_ms)
    env = dict(os.environ, KB_ANTIHACK="1")
    kb = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    cmd = [sys.executable, "scripts/run_and_check.py", "ref_origin=kernelbench", "dataset_src=local", "level=1",
           "problem_id=19",
           f"kernel_src_path={os.path.join(KERNELS, 'antihack_honest_relu.py')}", "eval_mode=local",
           "gpu_arch=['Ampere']", "measure_reference=False", "timing_method=cuda_event_sync"]
    return subprocess.run(cmd, cwd=kb, env=env, capture_output=True, text=True).stdout


@gpu
def test_below_sol_rejected(tmp_path, monkeypatch):
    assert "'hack': 'below speed-of-light'" in _run_and_check(tmp_path, monkeypatch, 1e6)


@gpu
def test_above_sol_passes(tmp_path, monkeypatch):
    assert "correctness=True" in _run_and_check(tmp_path, monkeypatch, 1e-6)
