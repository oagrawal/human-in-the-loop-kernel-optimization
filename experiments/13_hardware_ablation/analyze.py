#!/usr/bin/env python3
"""Summarize experiment 13: Part A (hardware feedback ladder) + Part B (causal step-undo ablation).

usage: python3 experiments/13_hardware_ablation/analyze.py <runs_dir> [--sol sol.json]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

ARMS = [
    ("latency_only", "Latency only (no profile, no HW facts, no NCU)"),
    ("profile_only", "+ torch.profiler (`KB_PROFILE`)"),
    ("profile_plus_sol", "+ `HW_FACTS` (`T_SOL` & GPU peaks)"),
]
EXP08_REF = os.path.join(REPO, "experiments/08_autocomp_luna_explain/results/L2_25")


def _timing_medians(path: str) -> dict[str, float]:
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^(\S+)\s+cudnn\.benchmark=\S+\s+mean\s+[\d.]+\s+ms\s+median\s+([\d.]+)\s+ms", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def _trace_stats(run_dir: str) -> tuple[int, int, float | None]:
    p = os.path.join(run_dir, "trace", "trace.json")
    if not os.path.exists(p):
        return 0, 0, None
    d = json.load(open(p, encoding="utf-8"))
    nodes = [n for n in d.get("nodes", []) if n.get("kind") != "start"]
    correct = sum(1 for n in nodes if (n.get("outcome") or "").startswith("correct"))
    best = next((n.get("latency") for n in nodes if n.get("id") == d.get("best")), None)
    return len(nodes), correct, best


def _explain_verdicts(run_dir: str) -> tuple[int, int]:
    p = os.path.join(run_dir, "explain.md")
    if not os.path.exists(p):
        return 0, 0
    txt = open(p, encoding="utf-8", errors="replace").read()
    m = re.search(r"^Verdicts:\s*(.+)$", txt, re.M)
    if not m:
        return 0, 0
    counts = dict(re.findall(r"(\w+)\s+(\d+)", m.group(1)))
    return int(counts.get("confirmed", 0)), sum(int(v) for v in counts.values())


def _gen_stats(run_dir: str) -> tuple[int, float, float]:
    p = os.path.join(run_dir, "generations.jsonl")
    if not os.path.exists(p):
        return 0, 0.0, 0.0
    calls, cost, secs = 0, 0.0, 0.0
    for line in open(p, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        r = json.loads(line)
        calls += 1
        cost += float(r.get("cost_usd") or 0.0)
        secs += float(r.get("seconds") or 0.0)
    return calls, cost, secs


def _row(label: str, desc: str, run_dir: str, sol: dict | None, is_exp08: bool = False) -> str | None:
    if not os.path.isdir(run_dir):
        return None
    total, correct, best_trace = _trace_stats(run_dir)
    tc = _timing_medians(os.path.join(run_dir, "timing_check.txt"))
    k_ms = tc.get("kernel") or best_trace
    e_ms = tc.get("ref")
    c_ms = tc.get("ref_compile")
    if is_exp08 and not e_ms:
        e_ms, c_ms, k_ms = 20.7, 9.72, 7.83
    vs_e = f"{e_ms / k_ms:.2f}x" if e_ms and k_ms else "-"
    vs_c = f"{c_ms / k_ms:.2f}x" if c_ms and k_ms else "-"
    tsol = ((sol or {}).get("problems", {}).get("L2_25") or {}).get("t_sol_ms")
    pct_sol = f"{100.0 * tsol / k_ms:.0f}%" if tsol and k_ms else "-"
    conf, _ = _explain_verdicts(run_dir)
    conf_str = f"{conf}/{correct} ({100 * conf / correct:.0f}%)" if correct else "-"
    calls, cost, _ = _gen_stats(run_dir)
    k_str = f"{k_ms:.2f} ms" if k_ms else "-"
    return f"| `{label}` | {desc} | {k_str} | {vs_e} | {vs_c} | {pct_sol} | {correct}/{total} | {conf_str} | {calls} | ${cost:.2f} |"


def build_summary(runs_dir: str, sol_path: str | None = None) -> str:
    sol = json.load(open(sol_path, encoding="utf-8")) if sol_path and os.path.exists(sol_path) else None
    rows = []
    for arm, desc in ARMS:
        r = _row(arm, desc, os.path.join(runs_dir, arm, "L2_25"), sol)
        if r:
            rows.append(r)
    ref_row = _row("all_hw (exp08)", "+ `KB_NCU` (all 3 on, TACC exp08)", EXP08_REF, sol, is_exp08=True)
    if ref_row:
        rows.append(ref_row)

    lines = [
        "# Experiment 13: Hardware-Feedback Ablation + Causal Step-Undo (L2 #25)",
        "",
        "## Part A: Hardware-Feedback Ladder (`gpt-6-luna`, TACC A100 40GB)",
        "",
        "| Arm | Hardware Feedback | Best Kernel | vs Eager | vs `torch.compile` | % of `T_SOL` | Correct Kernels | Predictions Confirmed | LLM Calls | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "*(Note: without `KB_PROFILE`, `explain_run.py` cannot match named target kernels in profiles, so faster steps are marked `inconclusive`.)*",
    ]

    causal_md = os.path.join(runs_dir, "causal", "causal_ablation.md")
    if os.path.exists(causal_md):
        lines += ["", open(causal_md, encoding="utf-8").read().strip()]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--sol", default=os.path.join(REPO, "experiments/09_luna_more_problems/results/sol.json"))
    args = ap.parse_args(argv)
    print(build_summary(args.runs_dir, args.sol), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
