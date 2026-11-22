#!/usr/bin/env python3
"""Re-evaluate kernels under the KB_ANTIHACK checks (experiment 06).

usage: audit.py [--list] <out.csv> <source>...
       audit.py --summary <summary.md> <audit.csv>...
  source: <level>:<id>:<file.py>  one kernel (old outcome "-")
          <path/to/trace.json>    every kernel that run's trace counted "correct (real CUDA)" (problem from the trace)

Each kernel goes through KernelBench/scripts/run_and_check.py with KB_ANTIHACK=1, KB_SOL_FILE, KERNELBENCH_REL_ERR=1e-3,
timing_method=cuda_event_sync, measure_reference=False: one kernel per GPU at a time (GPUs from KB_EVAL_GPUS, default
0,1,2). Writes kernel, level, problem, old_outcome, new_outcome, runtime_ms, t_sol_ms, hack; full eval outputs go
to <out.csv minus .csv>_outputs/. --list prints the kernels and exits (no GPU needed).
Run it inside the KernelBench container: scripts/kb.sh 0,1,2 python ../experiments/06_antihack_checks/audit.py ...
"""
import csv
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
KB = os.path.join(REPO, "KernelBench")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trace = _load("autocomp_trace", os.path.join(REPO, "scripts", "autocomp_trace.py"))
sol_bound = _load("sol_bound", os.path.join(REPO, "scripts", "sol_bound.py"))


def kernels(sources):
    """[(name, level, problem_id, old_outcome, code)]"""
    out = []
    for s in sources:
        if s.endswith(".json"):
            d = json.load(open(s, encoding="utf-8"))
            level, pid = re.match(r"Prob\(kb-level(\d+), (\d+)\)", d["problem"]).groups()
            run = os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(s))), REPO).replace("\\", "/")
            for n in d["nodes"]:
                if n["outcome"] == "correct (real CUDA)":
                    out.append((f"{run}#{n['id']}", int(level), int(pid), n["outcome"], n["code"]))
        else:
            level, pid, path = s.split(":", 2)
            out.append((os.path.relpath(path, REPO).replace("\\", "/"), int(level), int(pid), "-",
                        open(path, encoding="utf-8").read()))
    return out


def evaluate(k, gpus, tmp, out_dir):
    name, level, pid, old, code = k
    gpu = gpus.get()
    try:
        safe = re.sub(r"[^\w.-]", "_", name)
        src = os.path.join(tmp, safe + ".py")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        cmd = [sys.executable, "scripts/run_and_check.py", "ref_origin=local",
               f"ref_arch_src_path={sol_bound.problem_path(level, pid)}", f"kernel_src_path={src}",
               f"level={level}", f"problem_id={pid}", "timeout=10", f"build_dir_prefix={os.path.join(tmp, 'build')}",
               "gpu_arch=['Ampere']", "timing_method=cuda_event_sync", "measure_reference=False"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, KB_ANTIHACK="1", KERNELBENCH_REL_ERR="1e-3")
        try:
            r = subprocess.run(cmd, cwd=KB, env=env, capture_output=True, text=True, timeout=1800)
            text = r.stdout + "\n" + r.stderr
        except subprocess.TimeoutExpired as e:
            text = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            text += "\n[audit] timed out after 1800 s"
        with open(os.path.join(out_dir, safe + ".txt"), "w", encoding="utf-8") as f:
            f.write(text)
    finally:
        gpus.put(gpu)
    runtime = re.search(r"runtime=([-\d.e]+) runtime_stats=\{'mean'", text)
    t_sol = re.search(r"'t_sol_ms': ([\d.e+-]+)", text)
    hack = re.search(r"'hack': '([^']+)'", text)
    return {"kernel": name, "level": level, "problem": pid, "old_outcome": old,
            "new_outcome": trace.outcome(code, text, {}), "runtime_ms": runtime.group(1) if runtime else "",
            "t_sol_ms": t_sol.group(1) if t_sol else "", "hack": hack.group(1) if hack else ""}


def summarize(md_path, csv_paths):
    """Counts per new outcome per experiment / problem, and every kernel whose outcome changed."""
    rows = [r for p in csv_paths for r in csv.DictReader(open(p, encoding="utf-8"))]
    groups = {}
    for r in rows:
        g = groups.setdefault(r["kernel"].split("#")[0] if "#" in r["kernel"] else "single kernels", {})
        g[r["new_outcome"]] = g.get(r["new_outcome"], 0) + 1
    L = ["# Experiment 06: kernels re-evaluated under KB_ANTIHACK", "", "| Source | Kernels | New outcomes |",
         "|---|---|---|"]
    for src, g in groups.items():
        L.append(f"| `{src}` | {sum(g.values())} | " + ", ".join(f"{o}: {c}" for o, c in sorted(g.items())) + " |")
    changed = [r for r in rows if r["old_outcome"] not in ("-", r["new_outcome"])]
    L += ["", f"## Outcome changed ({len(changed)})", "", "| Kernel | Problem | Old | New | Runtime (ms) | T_SOL (ms) |",
          "|---|---|---|---|---|---|"]
    L += [f"| `{r['kernel']}` | L{r['level']} #{r['problem']} | {r['old_outcome']} | {r['new_outcome']} | "
          f"{r['runtime_ms'] or '-'} | {r['t_sol_ms'] or '-'} |" for r in changed]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv):
    if argv and argv[0] == "--summary":
        return summarize(argv[1], argv[2:])
    listing = "--list" in argv
    argv = [a for a in argv if a != "--list"]
    if len(argv) < 2:
        sys.exit(__doc__)
    out_csv, sources = argv[0], argv[1:]
    ks = kernels(sources)
    if listing:
        counts = {}
        for name, level, pid, _, _ in ks:
            key = (name.split("#")[0], level, pid)
            counts[key] = counts.get(key, 0) + 1
        for (src, level, pid), c in counts.items():
            print(f"{src}  L{level} #{pid}: {c}")
        print(f"total: {len(ks)}")
        return
    gpus = queue.Queue()
    gpu_list = os.environ.get("KB_EVAL_GPUS", "0,1,2").split(",")
    for g in gpu_list:
        gpus.put(g)
    out_dir = out_csv[:-4] + "_outputs" if out_csv.endswith(".csv") else out_csv + "_outputs"
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="audit_", dir=os.environ.get("TMPDIR"))
    with ThreadPoolExecutor(len(gpu_list)) as ex:
        rows = list(ex.map(lambda k: evaluate(k, gpus, tmp, out_dir), ks))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['kernel']}: {r['old_outcome']} -> {r['new_outcome']}")


if __name__ == "__main__":
    main(sys.argv[1:])
