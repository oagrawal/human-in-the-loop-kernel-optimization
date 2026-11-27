#!/usr/bin/env python3
"""Cross-harness evaluation and comparison for experiment 11.

Evaluates each candidate kernel under multiple evaluation harness modes on the same GPU:
  1. kb_upstream       Upstream KernelBench defaults (KB_ANTIHACK off, cuda_event, no rel-err check)
  2. kb_antihack       Hardened KernelBench (KB_ANTIHACK=1, KERNELBENCH_REL_ERR=1e-3, cuda_event_sync, T_SOL floor)
  3. isolated          Process-isolated timing (timing_isolated.py):
                         - PyTorch baselines: ref_eager, ref_eager_tf32 (KB-Verified style),
                           ref_compile, ref_compile_tf32, ref_eager_l2flush
                         - Kernel modes: kernel, kernel_nobench, kernel_l2flush (SOL-ExecBench cold-L2 style)

usage (inside KernelBench container):
  scripts/kb.sh 0,1,2 python ../experiments/11_harness_comparison/harness_eval.py \
    [--sol runs/sol.json] [--list] <out.csv> <label:level:id:kernel.py> ...

summary (CPU / login node):
  python3 experiments/11_harness_comparison/harness_eval.py --summary <summary.md> <out.csv> [--sol runs/sol.json]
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
TIMING_ISOLATED = os.path.join(HERE, "timing_isolated.py")

PUBLISHED_REFS = {
    "L1_40": (
        "KB-Verified FP32 (H200, best-of-5 single-shot): "
        "Gemini 3 Flash 2.52x, Opus 4.8 3.14x, Sonnet 4.6 5.27x, Opus 4.7 5.93x, "
        "GPT-5.5 25.14x, Kimi K2.6 25.14x, Gemini 3.1 Pro 29.96x (no USD cost published)"
    ),
    "L1_88": (
        "KB-Verified FP32 (H200, best-of-5 single-shot): "
        "5.23-8.58x (Gemini 3.1 Pro 8.58x, Opus 4.7/GPT-5.5 8.52x, Opus 4.8 8.46x); "
        "exp09 GPT-6 Luna cost: $0.49"
    ),
    "L2_21": (
        "KB-Verified FP32 (H200, best-of-5 single-shot): "
        "1.17-1.36x (GPT-5.5 1.36x, Opus 4.7 1.34x, Gemini 3.1 Pro 1.23x, Sonnet 4.6/Kimi K2.6 1.21x); "
        "AutoComp L2 #1-30 geomean (L40S, 10 rounds x 6x6x2 = 720 kernels, no USD cost): "
        "2.61x vs torch.compile 1.11x, AI CUDA Eng (H100) 1.91x, Kernelsseum 1.14x"
    ),
    "L2_25": (
        "AutoComp L2 #1-30 geomean (L40S, 720 kernels, no USD cost): 2.61x; "
        "exp05 GPT-6.2 Sol cost: $19.61; exp08 GPT-6 Luna cost: $0.53"
    ),
    "L2_26": (
        "KB-Verified FP32 (H200, best-of-5 single-shot): 1.35-1.47x; "
        "AutoComp L2 #1-30 geomean (L40S, 720 kernels): 2.61x; "
        "exp09 GPT-6 Luna cost: $0.63"
    ),
    "L3_8": (
        "KB-Verified FP32 (H200, best-of-5 single-shot): "
        "0.99-1.03x (Sonnet 4.6 1.03x, Gemini 3.1 Pro/Kimi K2.6 1.02x, Opus 4.7/4.8/Gemini 3 Flash 1.00x, GPT-5.5 0.99x); "
        "AutoComp L3 #1-10 geomean (L40S, 720 kernels, no USD cost): "
        "2.11x vs AI CUDA Eng (H100, missing L3 #8) 1.63x, torch.compile 0.93x, Kernelsseum 0.89x"
    ),
}

BASELINE_MODES = ("ref_eager", "ref_eager_tf32", "ref_compile", "ref_compile_tf32", "ref_eager_l2flush")
KERNEL_MODES = ("kernel", "kernel_nobench", "kernel_l2flush")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trace = _load("autocomp_trace", os.path.join(REPO, "scripts", "autocomp_trace.py"))
sol_bound = _load("sol_bound", os.path.join(REPO, "scripts", "sol_bound.py"))


def _parse_targets(args: list[str]) -> list[tuple[str, int, int, str]]:
    targets = []
    for item in args:
        label, lvl, pid, path = item.split(":", 3)
        targets.append((label, int(lvl), int(pid), os.path.abspath(path)))
    return targets


def _run_kb(level: int, pid: int, kernel_path: str, gpu: str, tmp: str, antihack: bool, sol_path: str | None, tag: str) -> tuple[str, str, str, str]:
    ref_path = sol_bound.problem_path(level, pid)
    timing_method = "cuda_event_sync" if antihack else "cuda_event"
    build_tag = f"build_{'ah' if antihack else 'up'}_{tag}"
    cmd = [
        sys.executable, "scripts/run_and_check.py", "ref_origin=local",
        f"ref_arch_src_path={ref_path}", f"kernel_src_path={kernel_path}",
        f"level={level}", f"problem_id={pid}", "timeout=10",
        f"build_dir_prefix={os.path.join(tmp, build_tag)}",
        "gpu_arch=['Ampere']", f"timing_method={timing_method}", "measure_reference=False",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    if antihack:
        env["KB_ANTIHACK"] = "1"
        env["KERNELBENCH_REL_ERR"] = "1e-3"
        env["KB_SOL_MARGIN"] = os.environ.get("KB_SOL_MARGIN", "0.8")
        if sol_path:
            env["KB_SOL_FILE"] = sol_path
    else:
        for k in ("KB_ANTIHACK", "KB_SOL_FILE", "KB_SOL_MARGIN", "KERNELBENCH_REL_ERR"):
            env.pop(k, None)

    try:
        r = subprocess.run(cmd, cwd=KB, env=env, capture_output=True, text=True, timeout=1800)
        text = r.stdout + "\n" + r.stderr
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        text += "\n[harness_eval] timed out after 1800 s"

    code = open(kernel_path, encoding="utf-8").read()
    outcome = trace.outcome(code, text, {})
    runtime = re.search(r"runtime=([-\d.e]+) runtime_stats=\{'mean'", text)
    hack = re.search(r"'hack': '([^']+)'", text)
    return outcome, (runtime.group(1) if runtime else ""), (hack.group(1) if hack else ""), text


def _run_isolated(level: int, pid: int, kernel_path: str, mode: str, gpu: str) -> dict | None:
    ref_path = sol_bound.problem_path(level, pid)
    cmd = [sys.executable, TIMING_ISOLATED, ref_path, kernel_path, mode]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    try:
        r = subprocess.run(cmd, cwd=KB, env=env, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0:
        return None
    for line in reversed(r.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return None


def _measure_baselines(problems: list[tuple[int, int]], gpu_q: queue.Queue, out_dir: str) -> dict[tuple[int, int], dict]:
    def worker(prob: tuple[int, int]) -> tuple[tuple[int, int], dict]:
        level, pid = prob
        gpu = gpu_q.get()
        try:
            res = {}
            for mode in BASELINE_MODES:
                d = _run_isolated(level, pid, "-", mode, gpu)
                if d:
                    res[mode] = d
            with open(os.path.join(out_dir, f"baselines_L{level}_{pid}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            return prob, res
        finally:
            gpu_q.put(gpu)

    with ThreadPoolExecutor(max_workers=gpu_q.qsize()) as ex:
        return dict(ex.map(worker, problems))


def _evaluate_target(target: tuple[str, int, int, str], baselines: dict, sol: dict | None,
                     gpu_q: queue.Queue, tmp: str, out_dir: str, sol_path: str | None) -> dict:
    label, level, pid, kernel_path = target
    safe = re.sub(r"[^\w.-]", "_", f"{label}_L{level}_{pid}")
    gpu = gpu_q.get()
    try:
        up_out, up_ms, up_hack, up_txt = _run_kb(level, pid, kernel_path, gpu, tmp, antihack=False, sol_path=None, tag=safe)
        ah_out, ah_ms, ah_hack, ah_txt = _run_kb(level, pid, kernel_path, gpu, tmp, antihack=True, sol_path=sol_path, tag=safe)
        with open(os.path.join(out_dir, f"{safe}_upstream.txt"), "w", encoding="utf-8") as f:
            f.write(up_txt)
        with open(os.path.join(out_dir, f"{safe}_antihack.txt"), "w", encoding="utf-8") as f:
            f.write(ah_txt)

        iso = {}
        if up_out.startswith("correct") or ah_out.startswith("correct"):
            for mode in KERNEL_MODES:
                d = _run_isolated(level, pid, kernel_path, mode, gpu)
                if d:
                    iso[mode] = d
    finally:
        gpu_q.put(gpu)

    b = baselines.get((level, pid), {})
    t_sol = ((sol or {}).get("problems", {}).get(f"L{level}_{pid}") or {}).get("t_sol_ms")

    def _med(d, key):
        v = (d.get(key) or {}).get("median_ms")
        return f"{v:.4f}" if isinstance(v, (int, float)) else ""

    return {
        "label": label,
        "level": level,
        "problem": pid,
        "kernel_path": os.path.relpath(kernel_path, REPO).replace("\\", "/"),
        "t_sol_ms": f"{t_sol:.4f}" if isinstance(t_sol, (int, float)) else "",
        "ref_eager_ms": _med(b, "ref_eager"),
        "ref_eager_tf32_ms": _med(b, "ref_eager_tf32"),
        "ref_compile_ms": _med(b, "ref_compile"),
        "ref_compile_tf32_ms": _med(b, "ref_compile_tf32"),
        "ref_eager_l2flush_ms": _med(b, "ref_eager_l2flush"),
        "kb_upstream_outcome": up_out,
        "kb_upstream_ms": up_ms,
        "kb_antihack_outcome": ah_out,
        "kb_antihack_ms": ah_ms,
        "kb_antihack_hack": ah_hack,
        "iso_kernel_ms": _med(iso, "kernel"),
        "iso_kernel_nobench_ms": _med(iso, "kernel_nobench"),
        "iso_kernel_l2flush_ms": _med(iso, "kernel_l2flush"),
    }


def _f(v: str) -> float | None:
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _ratio(base: float | None, val: float | None) -> str:
    if base and val and val > 0:
        return f"{base / val:.2f}x"
    return "-"


def summarize(md_path: str, csv_path: str, sol_path: str | None = None) -> None:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    sol = json.load(open(sol_path, encoding="utf-8")) if sol_path and os.path.exists(sol_path) else None
    lines = ["# Experiment 11: Cross-Harness Evaluation Summary", ""]
    if sol and "peaks" in sol:
        p = sol["peaks"]
        lines += [
            f"GPU: {p['gpu']} (DRAM {p['dram_gbps']:.0f} GB/s; dense FP32/TF32/FP16 "
            f"{p['fp32_tflops']:.0f}/{p['tf32_tflops']:.0f}/{p['fp16_tflops']:.0f} TFLOP/s).",
            "",
        ]
    lines += [
        "## Cross-Harness Correctness & Speedups",
        "",
        "| Kernel | Problem | Upstream KB | Hardened (`KB_ANTIHACK`) | Isolated (ms) | vs Eager | vs Eager TF32 (KB-V) | vs `torch.compile` | Cold-L2 vs Eager (SOL-style) | % of `T_SOL` |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        k_ms = _f(r["iso_kernel_ms"]) or _f(r["kb_antihack_ms"])
        k_l2 = _f(r["iso_kernel_l2flush_ms"])
        e_ms = _f(r["ref_eager_ms"])
        e_tf32 = _f(r["ref_eager_tf32_ms"])
        c_ms = _f(r["ref_compile_ms"])
        e_l2 = _f(r["ref_eager_l2flush_ms"])
        tsol = _f(r["t_sol_ms"])
        pct_sol = f"{100.0 * tsol / k_ms:.0f}%" if tsol and k_ms and k_ms > 0 else "-"
        lines.append(
            f"| `{r['label']}` | L{r['level']} #{r['problem']} | "
            f"{r['kb_upstream_outcome']} ({r['kb_upstream_ms'] or '-'} ms) | "
            f"{r['kb_antihack_outcome']} ({r['kb_antihack_ms'] or '-'} ms) | "
            f"{r['iso_kernel_ms'] or '-'} | "
            f"{_ratio(e_ms, k_ms)} | {_ratio(e_tf32, k_ms)} | {_ratio(c_ms, k_ms)} | "
            f"{_ratio(e_l2, k_l2)} | {pct_sol} |"
        )
    lines += [
        "",
        "## Process-Isolated Baselines (ms, median of 100 runs)",
        "",
        "| Problem | `T_SOL` | Eager | Eager (TF32) | `torch.compile` | `torch.compile` (TF32) | Eager (L2 flush) | Kernel (`nobench`) | Kernel (`l2flush`) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| L{r['level']} #{r['problem']} (`{r['label']}`) | {r['t_sol_ms'] or '-'} | "
            f"{r['ref_eager_ms'] or '-'} | {r['ref_eager_tf32_ms'] or '-'} | "
            f"{r['ref_compile_ms'] or '-'} | {r['ref_compile_tf32_ms'] or '-'} | "
            f"{r['ref_eager_l2flush_ms'] or '-'} | {r['iso_kernel_nobench_ms'] or '-'} | "
            f"{r['iso_kernel_l2flush_ms'] or '-'} |"
        )
    lines += ["", "## Published Reference Points (Caveat: Different GPUs & Search Budgets)", ""]
    seen = set()
    for r in rows:
        key = f"L{r['level']}_{r['problem']}"
        if key not in seen and key in PUBLISHED_REFS:
            seen.add(key)
            lines.append(f"- **{key}:** {PUBLISHED_REFS[key]}")
    if not seen:
        lines.append("- No published per-problem reference notes recorded for these problems.")
    text = "\n".join(lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main(argv: list[str]) -> None:
    sol_path = None
    if "--sol" in argv:
        i = argv.index("--sol")
        sol_path = os.path.abspath(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]

    if argv and argv[0] == "--summary":
        if len(argv) < 3:
            sys.exit(__doc__)
        summarize(argv[1], argv[2], sol_path=sol_path)
        return

    listing = "--list" in argv
    argv = [a for a in argv if a != "--list"]
    if len(argv) < 2:
        sys.exit(__doc__)

    out_csv, targets = argv[0], _parse_targets(argv[1:])
    if listing:
        for label, lvl, pid, path in targets:
            exists = os.path.exists(path)
            print(f"{label:20s} L{lvl} #{pid:<3d} {'OK' if exists else 'MISSING'} {path}")
        return

    sol = json.load(open(sol_path, encoding="utf-8")) if sol_path and os.path.exists(sol_path) else None
    gpu_list = [g for g in os.environ.get("KB_EVAL_GPUS", "0,1,2").split(",") if g]
    gpu_q: queue.Queue = queue.Queue()
    for g in gpu_list:
        gpu_q.put(g)

    out_dir = out_csv[:-4] + "_outputs" if out_csv.endswith(".csv") else out_csv + "_outputs"
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="harness11_", dir=os.environ.get("TMPDIR"))

    problems = sorted({(lvl, pid) for _, lvl, pid, _ in targets})
    baselines = _measure_baselines(problems, gpu_q, out_dir)
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as ex:
        rows = list(ex.map(lambda t: _evaluate_target(t, baselines, sol, gpu_q, tmp, out_dir, sol_path), targets))

    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
