# LOCAL PATCH (new file, experiment 05): per-op GPU time of one KernelBench solution, for AutoComp's hardware feedback.
# usage: python kb_profile.py <ref_file.py> <solution.py> <out.json>
# Runs ModelNew on the reference's inputs (fp32), 3 warm-up calls, then 3 profiled calls with torch.profiler.
# Writes {"total_ms", "kernels": [[name, ms, pct], ...], "ops": [[name, ms, pct], ...], "feedback": [str, ...]}
# (times are per call; "kernels" are GPU kernels, "ops" PyTorch operators by self GPU time).
import importlib.util, json, sys, types

import torch
from torch.profiler import ProfilerActivity, profile

N_CALLS = 3
TOP = 6


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def short(name, n=110):
    return name if len(name) <= n else name[: n - 3] + "..."


def main(ref_path, sol_path, out_path):
    ref, sol = load(ref_path, "ref_mod"), load(sol_path, "sol_mod")
    torch.manual_seed(42)
    init = ref.get_init_inputs()
    model = sol.ModelNew(*init).cuda()
    torch.manual_seed(42)
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref.get_inputs()]
    with torch.no_grad():
        for _ in range(3):
            model(*inputs)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(N_CALLS):
                model(*inputs)
            torch.cuda.synchronize()

    def dev_us(e):
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0

    kernels, ops = [], []
    for e in prof.key_averages():
        t = dev_us(e) / N_CALLS / 1000.0
        if t <= 0:
            continue
        is_kernel = str(getattr(e, "device_type", "")).endswith("CUDA")
        (kernels if is_kernel else ops).append((e.key, t))
    total = sum(t for _, t in kernels) or 1e-9
    kernels.sort(key=lambda x: -x[1]); ops.sort(key=lambda x: -x[1])
    k = [[short(n), round(t, 3), round(100 * t / total, 1)] for n, t in kernels]
    o = [[short(n), round(t, 3), round(100 * t / total, 1)] for n, t in ops]

    fb = [f"Profile of this code (torch.profiler, GPU time per forward call, total {total:.2f} ms):"]
    fb.append("GPU kernels: " + "; ".join(f"{n} {t:.2f} ms ({p:.0f}%)" for n, t, p in k[:TOP]))
    if o:
        fb.append("PyTorch operators (self GPU time): " + "; ".join(f"{n} {t:.2f} ms ({p:.0f}%)" for n, t, p in o[:TOP]))
    json.dump({"total_ms": round(total, 3), "kernels": k, "ops": o, "feedback": fb}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
