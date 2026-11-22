#!/usr/bin/env python3
"""Speed-of-light (SOL) bound per KernelBench problem: the fastest any kernel could run on this GPU.

    T_SOL = max(FLOPs / peak dense FLOP rate, bytes / peak DRAM bandwidth)

- FLOPs: torch.utils.flop_counter over one forward of the PyTorch reference (matmuls / convolutions; elementwise ops
  are not counted, which keeps T_SOL a lower bound). Run on the meta device: shapes only, no GPU, no memory.
- bytes: inputs + parameters + buffers + outputs, each moved once (perfect fusion: no intermediate reaches DRAM).
- peaks: measured on this node's GPU (best of 20): device-to-device copy for bandwidth, torch.mm for FP32 / TF32 /
  FP16. The compute peak is the fastest dense rate (FP16 Tensor Cores), not the problem's precision: an exact kernel
  can use a faster unit for part of the work (experiment 05: TF32 screening + exact FP32 refinement).

Used by the anti-hack check (KB_SOL_FILE in KernelBench/scripts/run_and_check.py: a kernel faster than
T_SOL x KB_SOL_MARGIN is rejected) and, later, by the explainability report (% of SOL).

usage: python scripts/sol_bound.py --out sol.json --problem 2:25 [--problem 1:23 ...]
"""
import argparse
import importlib.util
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBLEMS = os.path.join(REPO, "KernelBench", "KernelBench")


def sol_time_ms(flops: float, nbytes: float, peaks: dict) -> float:
    return 1e3 * max(flops / (peaks["dense_tflops"] * 1e12), nbytes / (peaks["dram_gbps"] * 1e9))


def problem_path(level: int, problem_id: int) -> str:
    d = os.path.join(PROBLEMS, f"level{level}")
    match = [f for f in os.listdir(d) if f.split("_", 1)[0] == str(problem_id)]
    if len(match) != 1:
        raise FileNotFoundError(f"level {level} problem {problem_id}: {match}")
    return os.path.join(d, match[0])


def _tensors(x):
    import torch
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for y in x for t in _tensors(y)]
    return []


def count_problem(ref_path: str) -> dict:
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    spec = importlib.util.spec_from_file_location("sol_ref", ref_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with torch.device("meta"), torch.no_grad():
        model = mod.Model(*mod.get_init_inputs())
        inputs = mod.get_inputs()
        counter = FlopCounterMode(display=False)
        with counter:
            out = model(*inputs)
    nbytes = sum(t.nbytes for t in _tensors(inputs) + _tensors(out))
    nbytes += sum(t.nbytes for t in list(model.parameters()) + list(model.buffers()))
    return {"flops": float(counter.get_total_flops()), "bytes": float(nbytes)}


def measure_peaks(device: int = 0) -> dict:
    import torch
    torch.cuda.set_device(device)

    def best_ms(fn, reps=20):
        fn(); torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return min(times)

    src = torch.empty(1 << 28, dtype=torch.float32, device="cuda")  # 1 GiB
    dst = torch.empty_like(src)
    peaks = {"gpu": torch.cuda.get_device_name(device),
             "dram_gbps": 2 * src.nbytes / best_ms(lambda: dst.copy_(src)) / 1e6}
    del src, dst
    n = 8192
    tf32_saved = torch.backends.cuda.matmul.allow_tf32
    for key, dtype, tf32 in (("fp32_tflops", torch.float32, False), ("tf32_tflops", torch.float32, True),
                             ("fp16_tflops", torch.float16, False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a, b = torch.randn(n, n, device="cuda", dtype=dtype), torch.randn(n, n, device="cuda", dtype=dtype)
        peaks[key] = 2 * n ** 3 / best_ms(lambda: torch.mm(a, b)) / 1e9
        del a, b
    torch.backends.cuda.matmul.allow_tf32 = tf32_saved
    peaks["dense_tflops"] = max(peaks["fp32_tflops"], peaks["tf32_tflops"], peaks["fp16_tflops"])
    return peaks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--problem", action="append", required=True, help="<level>:<id>, e.g. 2:25")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    peaks = measure_peaks(args.device)
    problems = {}
    for p in args.problem:
        level, pid = (int(v) for v in p.split(":"))
        c = count_problem(problem_path(level, pid))
        compute_ms = 1e3 * c["flops"] / (peaks["dense_tflops"] * 1e12)
        memory_ms = 1e3 * c["bytes"] / (peaks["dram_gbps"] * 1e9)
        problems[f"L{level}_{pid}"] = c | {"t_sol_ms": sol_time_ms(c["flops"], c["bytes"], peaks),
                                           "bound": "compute" if compute_ms >= memory_ms else "memory"}
    with open(args.out, "w") as f:
        json.dump({"peaks": peaks, "problems": problems}, f, indent=1)
    print(json.dumps({"peaks": peaks, "problems": problems}, indent=1))


if __name__ == "__main__":
    main()
