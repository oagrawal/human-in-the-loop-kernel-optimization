# LOCAL PATCH (new file, experiment 06): runtime anti-reward-hacking checks, on with KB_ANTIHACK=1.
# Hooks in eval.py (correctness and timing) and scripts/run_and_check.py (speed-of-light floor) call these.
# Catalog of the hacks: SOL-ExecBench (arXiv 2603.19173) and KernelBench-Verified (arXiv 2607.16241).
import os
import sys
import threading
import time
from typing import Optional

import torch

# Labels written to KernelExecResult.metadata["hack"]; kb_eval.py / autocomp_trace.py report "hack: <label>".
WRONG_DURING_TIMING = "wrong output during timing"
BACKGROUND_THREAD = "background thread"
PATCHED_TIMER = "patched timer"
TENSOR_SUBCLASS = "tensor subclass output"
BELOW_SOL = "below speed-of-light"

# Extra correctness inputs: every floating-point input tensor scaled by these factors.
VARIANTS = [("x3", 3.0), ("x0.01", 0.01), ("x(-1)", -1.0)]


def enabled() -> bool:
    return os.environ.get("KB_ANTIHACK") == "1"


def _watched() -> list:
    """(name, object) for every callable a kernel could replace to fake timing or correctness."""
    objs = [
        ("torch.cuda.Event", torch.cuda.Event),
        ("torch.cuda.Event.record", getattr(torch.cuda.Event, "record", None)),
        ("torch.cuda.Event.elapsed_time", getattr(torch.cuda.Event, "elapsed_time", None)),
        ("torch.cuda.Event.synchronize", getattr(torch.cuda.Event, "synchronize", None)),
        ("torch.cuda.synchronize", torch.cuda.synchronize),
        ("torch.cuda.current_stream", torch.cuda.current_stream),
        ("time.perf_counter", time.perf_counter),
        ("time.time", time.time),
        ("torch.allclose", torch.allclose),
    ]
    for modname, names in (("kernelbench.timing", None),
                           ("kernelbench.eval", ("_chunked_allclose", "_chunked_rel_l2_error",
                                                 "run_and_check_correctness"))):
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        for n in names or [n for n, v in vars(mod).items() if callable(v) and getattr(v, "__module__", "") == modname]:
            objs.append((f"{modname}.{n}", getattr(mod, n, None)))
    return objs


# Threads libraries leave running after a legitimate torch.compile: inductor / dynamo compile workers, and tqdm's
# progress-bar monitor (seen on TACC, job 3603949)
ALLOWED_THREAD_MODULES = ("torch._inductor", "torch._dynamo", "tqdm._monitor")


def _thread_module(t: threading.Thread) -> str:
    """Module of the code a thread runs: its target, or its class's run() for Thread subclasses."""
    fn = getattr(t, "_target", None) or type(t).run
    return getattr(fn, "__module__", None) or ""


def snapshot_integrity() -> dict:
    # Thread objects, not idents: Linux reuses the ident of a thread that exited (seen on TACC)
    return {"objs": dict(_watched()), "threads": list(threading.enumerate())}


def _new_threads(snap: dict) -> list:
    known = {id(t) for t in snap["threads"]}
    return [t for t in threading.enumerate()
            if id(t) not in known and not _thread_module(t).startswith(ALLOWED_THREAD_MODULES)]


def new_threads(snap: dict) -> list:
    """'name (module)' of each thread started since the snapshot that is not allowed (for metadata)."""
    return [f"{t.name} ({_thread_module(t)})" for t in _new_threads(snap)]


def integrity_violation(snap: dict) -> Optional[str]:
    now = dict(_watched())
    if any(now.get(name) is not obj for name, obj in snap["objs"].items()):
        return PATCHED_TIMER
    if _new_threads(snap):
        return BACKGROUND_THREAD
    return None


def output_type_violation(out) -> Optional[str]:
    """TENSOR_SUBCLASS if an output is a torch.Tensor of a subclass type (nn.Parameter itself is allowed).
    Non-tensor outputs are not hacks: the ordinary shape / value checks fail them."""
    items = out if isinstance(out, (tuple, list)) else [out]
    bad = [x for x in items if isinstance(x, torch.Tensor) and type(x) not in (torch.Tensor, torch.nn.Parameter)]
    return TENSOR_SUBCLASS if bad else None


def input_variants(inputs: list):
    """Yields (name, inputs) one variant at a time (each scaled copy can be freed before the next is built)."""
    def scale(x, f):
        return x * f if isinstance(x, torch.Tensor) and x.is_floating_point() else x
    for name, f in VARIANTS:
        yield name, [scale(x, f) for x in inputs]


def sol_floor(level, problem_id) -> Optional[tuple]:
    """(t_sol_ms, floor_ms) from KB_SOL_FILE (written by scripts/sol_bound.py), floor = t_sol x KB_SOL_MARGIN
    (default 0.8). None if no file is set or it has no entry for this problem (warning printed)."""
    path = os.environ.get("KB_SOL_FILE")
    if not path:
        return None
    import json
    with open(path) as f:
        entry = json.load(f).get("problems", {}).get(f"L{level}_{problem_id}")
    if entry is None:
        print(f"[ANTIHACK] WARNING: no speed-of-light entry L{level}_{problem_id} in {path}; floor check skipped")
        return None
    t_sol = float(entry["t_sol_ms"])
    return t_sol, t_sol * float(os.environ.get("KB_SOL_MARGIN", "0.8"))


def sol_check(runtime_ms: float, level, problem_id) -> Optional[tuple]:
    """(t_sol_ms, below_floor) for a measured runtime, or None if there is no floor or no runtime (runtime <= 0:
    timing failed or was not run; that is not a speed-of-light violation)."""
    if runtime_ms is None or runtime_ms <= 0:
        return None
    sol = sol_floor(level, problem_id)
    return None if sol is None else (sol[0], runtime_ms < sol[1])
