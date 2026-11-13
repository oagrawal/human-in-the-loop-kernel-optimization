"""PyTorch baseline times (eager and torch.compile, fp32) for KernelBench problems.

Same calls as KernelBench's scripts/generate_baseline_time.py, but fp32 (to match eval's default
precision; upstream times bf16), non-interactive, per level, and resumable (skips problems already timed).
A problem whose reference fails to run is stored as null and logged (e.g. 95_CrossEntropyLoss).

usage (from KernelBench/, via scripts/kb.sh): python baseline_times.py <out_dir> <level> [first last]
"""
import json, os, sys, traceback
import torch
from kernelbench.dataset import construct_kernelbench_dataset, fetch_ref_arch_from_dataset
from kernelbench.timing import measure_ref_program_time

out_dir, level = sys.argv[1], int(sys.argv[2])
first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (None, None)
dataset = construct_kernelbench_dataset(level)
ids = [i for i in dataset.get_problem_ids() if first is None or first <= i <= last]
os.makedirs(out_dir, exist_ok=True)
configs = {
    "baseline_time_torch.json": dict(use_torch_compile=False, torch_compile_backend=None, torch_compile_options=None),
    "baseline_time_torch_compile_inductor_default.json": dict(use_torch_compile=True, torch_compile_backend="inductor", torch_compile_options="default"),
}
for fname, kwargs in configs.items():
    path = os.path.join(out_dir, fname)
    results = json.load(open(path)) if os.path.exists(path) else {}
    timings = results.setdefault(f"level{level}", {})
    for pid in ids:
        _, name, src = fetch_ref_arch_from_dataset(dataset, pid)
        if name in timings:
            continue
        try:
            timings[name] = measure_ref_program_time(ref_arch_name=name, ref_arch_src=src, device=torch.device("cuda:0"),
                                                     verbose=False, precision="fp32", **kwargs)
        except Exception:
            timings[name] = None
            print(traceback.format_exc()[-600:], flush=True)
        print(fname, name, "FAILED" if timings[name] is None else timings[name]["mean"], flush=True)
        torch.cuda.empty_cache()
        json.dump(results, open(path, "w"), indent=1)
