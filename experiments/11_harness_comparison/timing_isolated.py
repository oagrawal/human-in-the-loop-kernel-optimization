#!/usr/bin/env python3
"""Process-isolated timing helper for cross-harness comparison (experiment 11).

Runs exactly one configuration per process so module imports or process-wide
flags (torch.backends.cudnn.benchmark, allow_tf32) cannot leak into baselines.

usage:
  python timing_isolated.py <ref.py> <kernel.py|-> <mode>

modes:
  ref_eager          PyTorch eager (default TF32 / cudnn.benchmark=False)
  ref_eager_tf32     PyTorch eager with matmul & cuDNN TF32 enabled (KernelBench-Verified baseline)
  ref_compile        torch.compile (inductor default)
  ref_compile_tf32   torch.compile with matmul & cuDNN TF32 enabled
  ref_eager_l2flush  PyTorch eager with 80 MB L2 cache flush before each call (cold-L2)
  kernel             Candidate ModelNew (keeps whatever settings the kernel sets)
  kernel_nobench     Candidate ModelNew with cudnn.benchmark forced False
  kernel_l2flush     Candidate ModelNew with 80 MB L2 cache flush before each call (SOL-ExecBench style)
"""
import importlib.util
import json
import statistics
import sys

import torch


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(ref_path: str, kernel_path: str, mode: str) -> None:
    ref = _load(ref_path, "ref_mod")
    torch.backends.cudnn.benchmark = False
    if mode.endswith("_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(42)
    init_inputs = ref.get_init_inputs()
    if mode.startswith("kernel"):
        if kernel_path == "-":
            raise ValueError(f"mode {mode} requires a kernel path")
        model = _load(kernel_path, "sol_mod").ModelNew(*init_inputs).cuda()
        if mode == "kernel_nobench":
            torch.backends.cudnn.benchmark = False
    elif mode.startswith("ref_"):
        model = ref.Model(*init_inputs).cuda()
        if "compile" in mode:
            model = torch.compile(model)
    else:
        raise ValueError(f"unknown mode: {mode}")

    torch.manual_seed(42)
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()]
    l2_buf = torch.empty(20 * 1024 * 1024, dtype=torch.float32, device="cuda") if mode.endswith("_l2flush") else None

    times = []
    with torch.no_grad():
        for i in range(105):
            if l2_buf is not None:
                l2_buf.zero_()
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            model(*inputs)
            b.record()
            torch.cuda.synchronize()
            if i >= 5:
                times.append(a.elapsed_time(b))

    out = {
        "mode": mode,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
        "mean_ms": round(statistics.mean(times), 4),
        "median_ms": round(statistics.median(times), 4),
        "min_ms": round(min(times), 4),
        "gpu": torch.cuda.get_device_name(),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
