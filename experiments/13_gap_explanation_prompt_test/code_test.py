#!/usr/bin/env python3
"""Experiment 13, coding test: can a model write the kernel a good plan asks for?

Takes the L2 #25 prompt test's plans that fuse min / tanh into the convolution (prompt_test.moves_25), puts each into
the real code-generation prompt that experiment 10's search used for the same kernel (the logged prompt with its plan
swapped), asks each coder for code, and runs every kernel, plus each base kernel, through the search's own checks
(scripts/run_and_check.py: anti-hack, 1e-3 relative error, timing). No search: one attempt per plan and sample.

usage (mew2, from this folder, with envs/autocomp's python and ~/.openai_env sourced):
  python code_test.py gen --coder gpt-6-luna:high --coder gpt-6.2-sol:low [--plans 8] [--samples 2]
         [--plans-file <prompt test plans.jsonl>] [--out <dir>]     (the same two options for eval and summary)
  python code_test.py eval          (one kernel per GPU, 4 at a time)
  python code_test.py summary
"""
import argparse
import concurrent.futures as cf
import json
import os
import queue
import re
import subprocess
import sys
from pathlib import Path

import prompt_test as pt

HERE = Path(__file__).resolve().parent
REPO = pt.REPO
sys.path.insert(0, str(REPO / "autocomp"))
OUT = HERE / "runs/L2_25_code"
PLANS = HERE / "runs/L2_25/gpt-6-luna_high/plans.jsonl"
RUN10 = REPO / "experiments/10_verified_notes/results"
REF = next((REPO / "KernelBench/KernelBench/level2").glob("25_*.py"))
CHECK_ENV = {"KERNELBENCH_REL_ERR": "1e-3", "KB_TIMING_METHOD": "cuda_event_sync", "KB_ANTIHACK": "1",
             "KB_SOL_FILE": str(RUN10 / "sol_mew2.json"), "KB_SOL_MARGIN": "0.8", "KB_MEASURE_REFERENCE": "0"}


def base_of(key):
    """'none:6.3' -> (that kernel's measurement, the code prompt its search used for a step from it)."""
    run, step = key.split(":")
    recs = pt.load(RUN10 / run / "claims.jsonl")
    meas = next(r["child_meas"] | {"total_ms": r["child_ms"]} for r in recs if r["step"] == step)
    plans = [r["plan"] for r in recs if r.get("parent_meas", {}).get("code") == meas["code"] and r.get("plan")]
    for g in pt.load(RUN10 / run / "generations.jsonl"):
        text = g["prompt"][0]["content"] if g.get("phase") == "code_generation" else ""
        plan = next((p for p in plans if p in text), None)
        if plan:
            return meas, text, plan
    raise LookupError(f"no logged code prompt for a step from {key}")


def pick(n):
    """n plans from the explained version that fuse into the convolution, spread over the base kernels."""
    rows = [r for r in pt.load(PLANS) if r["variant"] == "explained" and "fuse" in pt.moves_25(r.get("plan"))]
    by_kernel = {}
    for r in sorted(rows, key=lambda r: (r["kernel"], r["sample"])):
        by_kernel.setdefault(r["kernel"], []).append(r)
    out = []
    while len(out) < n and any(by_kernel.values()):
        for k in sorted(by_kernel):
            if by_kernel[k] and len(out) < n:
                out.append(by_kernel[k].pop(0))
    return out


def gen(a):
    from autocomp.agents.llm_agent import extract
    from openai import OpenAI
    client, jobs = OpenAI(timeout=1800), []
    (OUT / "kernels").mkdir(parents=True, exist_ok=True)
    bases = {}
    for i, r in enumerate(pick(a.plans)):
        if r["kernel"] not in bases:
            bases[r["kernel"]] = base_of(r["kernel"])
            (OUT / "kernels" / f"base_{r['kernel'].replace(':', '_')}.py").write_text(bases[r["kernel"]][0]["code"])
        _, template, old_plan = bases[r["kernel"]]
        prompt = template.replace(old_plan, r["plan"])
        for coder in a.coder:
            model, effort = coder.split(":")
            jobs += [(f"p{i}_{model}_{s}", r["kernel"], model, effort, prompt) for s in range(a.samples)]
    settings = lambda m, e: {"model": m, "max_output_tokens": 60000, "reasoning": {"effort": e}}
    with cf.ThreadPoolExecutor(16) as pool, open(OUT / "gen.jsonl", "a") as f:
        futs = {pool.submit(pt.ask, client, p, settings(m, e)): (kid, k, m) for kid, k, m, e, p in jobs}
        for fu in cf.as_completed(futs):
            kid, k, m = futs[fu]
            try:
                r = fu.result()
                (OUT / "kernels" / f"{kid}.py").write_text(extract(r["plan"]))
                row = {"id": kid, "base": k, "coder": m, "in": r["in"], "out": r["out"]}
            except Exception as e:  # noqa: BLE001
                row = {"id": kid, "base": k, "coder": m, "error": repr(e)}
            f.write(json.dumps(row) + "\n")
            f.flush()


def check(path, gpu):
    """One kernel through run_and_check.py on one GPU -> compiled / correct / ms / hack."""
    cmd = [str(REPO / "scripts/kb.sh"), str(gpu), str(REPO / "envs/kb/bin/python"), "scripts/run_and_check.py",
           "ref_origin=local", f"ref_arch_src_path={REF}", f"kernel_src_path={path}", "level=2", "problem_id=25",
           "timeout=10", f"build_dir_prefix={OUT / 'build' / path.stem}", "gpu_arch=['Ampere']",
           "timing_method=cuda_event_sync"]
    env = os.environ | CHECK_ENV | {"KB_NAME": f"code_test_{path.stem}"}
    try:
        log = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1200).stdout
    except subprocess.TimeoutExpired:
        return {"compiled": None, "correct": False, "error": "timeout"}
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs" / f"{path.stem}.txt").write_text(log)
    m = re.search(r"compiled=(\w+) correctness=(\w+) metadata=(\{.*?\}) runtime=([-\d.]+)", log)
    if not m:
        return {"compiled": None, "correct": False, "error": "no result line"}
    hack = re.search(r"'hack': '([^']*)'", m.group(3))
    return {"compiled": m.group(1) == "True", "correct": m.group(2) == "True", "ms": float(m.group(4)),
            "hack": hack.group(1) if hack else None}


def evaluate(a):
    done = {r["id"] for r in pt.load(OUT / "eval.jsonl")} if (OUT / "eval.jsonl").exists() else set()
    todo = [p for p in sorted((OUT / "kernels").glob("*.py")) if p.stem not in done]
    gpus = queue.Queue()
    for g in range(4):
        gpus.put(g)

    def run(path):
        g = gpus.get()
        try:
            return path, check(path, g)
        finally:
            gpus.put(g)

    with cf.ThreadPoolExecutor(4) as pool, open(OUT / "eval.jsonl", "a") as f:
        for path, r in pool.map(run, todo):
            f.write(json.dumps({"id": path.stem} | r) + "\n")
            f.flush()


def summary(a):
    gens = {r["id"]: r for r in pt.load(OUT / "gen.jsonl")}
    ev = {r["id"]: r for r in pt.load(OUT / "eval.jsonl")}
    base_ms = {k[len("base_"):].replace("_", ":", 1): r.get("ms") for k, r in ev.items() if k.startswith("base_") and r["correct"]}
    failed = sorted(k for k, r in ev.items() if k.startswith("base_") and not r["correct"])
    if failed:  # the base kernels passed in their own search: if one fails here, the harness is broken, not the coder
        return print(f"INVALID: base kernels failed {failed}; fix the harness before reading any result (logs/)")
    print("Base kernels (re-timed now):", {k: v for k, v in sorted(base_ms.items())}, "\n")
    print("| Coder | Kernels | Compiled | Correct | Faster than its base | Best correct (ms) | Cost |\n|---|---|---|---|---|---|---|")
    for coder in sorted({g["coder"] for g in gens.values()}):
        rows = [(g, ev.get(i, {})) for i, g in gens.items() if g["coder"] == coder]
        ok = [(g, e) for g, e in rows if e.get("correct")]
        faster = [1 for g, e in ok if base_ms.get(g["base"]) and e["ms"] < base_ms[g["base"]]]
        pin, pout = pt.PRICE.get(coder, (0, 0))
        cost = sum(g.get("in", 0) * pin + g.get("out", 0) * pout for g, _ in rows) / 1e6
        best = min((e["ms"] for _, e in ok), default=None)
        print(f"| {coder} | {len(rows)} | {sum(bool(e.get('compiled')) for _, e in rows)} | {len(ok)} | {len(faster)} | "
              f"{best if best is not None else '-'} | ${cost:.2f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("gen", "eval", "summary"))
    p.add_argument("--coder", action="append", default=[], help="MODEL:EFFORT, repeatable")
    p.add_argument("--plans", type=int, default=8)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--plans-file", default=str(PLANS))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    PLANS, OUT = Path(a.plans_file).resolve(), Path(a.out).resolve()  # absolute: the checker runs from KernelBench/
    {"gen": gen, "eval": evaluate, "summary": summary}[a.step](a)
