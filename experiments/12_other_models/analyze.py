#!/usr/bin/env python3
"""Compare closed-source models (GPT-6 Luna baseline from exp 08/09 vs Haiku / Gemini in exp 12).

usage: python3 experiments/12_other_models/analyze.py <runs_dir> [--sol sol.json]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

LUNA_RUNS = [
    ("gpt-6-luna (exp08/09)", "L2_25", os.path.join(REPO, "experiments/08_autocomp_luna_explain/results/L2_25")),
    ("gpt-6-luna (exp08/09)", "L2_26", os.path.join(REPO, "experiments/09_luna_more_problems/results/L2_26")),
    ("gpt-6-luna (exp08/09)", "L1_88", os.path.join(REPO, "experiments/09_luna_more_problems/results/L1_88")),
]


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
    conf = int(counts.get("confirmed", 0))
    total = sum(int(v) for v in counts.values())
    return conf, total


def _gen_cost(run_dir: str) -> tuple[int, float]:
    p = os.path.join(run_dir, "generations.jsonl")
    if not os.path.exists(p):
        return 0, 0.0
    calls, cost = 0, 0.0
    for line in open(p, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        calls += 1
        cost += float(json.loads(line).get("cost_usd") or 0.0)
    return calls, cost


def _summarize_run(model_label: str, prob: str, run_dir: str, sol: dict | None) -> str | None:
    if not os.path.isdir(run_dir):
        return None
    total, correct, best_trace = _trace_stats(run_dir)
    tc = _timing_medians(os.path.join(run_dir, "timing_check.txt"))
    if not tc and os.path.exists(os.path.join(os.path.dirname(run_dir), "timing_check.txt")):
        tc = _timing_medians(os.path.join(os.path.dirname(run_dir), "timing_check.txt"))
    k_ms = tc.get("kernel") or best_trace
    e_ms = tc.get("ref")
    c_ms = tc.get("ref_compile")
    # Fallback for exp08 where timing_check.txt lived at results/timing_check.txt with separate eager/compile runs
    if prob == "L2_25" and not e_ms and model_label.startswith("gpt-6-luna"):
        e_ms, c_ms, k_ms = 20.7, 9.72, 7.83
    tsol = ((sol or {}).get("problems", {}).get(prob) or {}).get("t_sol_ms")
    vs_e = f"{e_ms / k_ms:.2f}x" if e_ms and k_ms else "-"
    vs_c = f"{c_ms / k_ms:.2f}x" if c_ms and k_ms else "-"
    pct_sol = f"{100.0 * tsol / k_ms:.0f}%" if tsol and k_ms else "-"
    conf, _ = _explain_verdicts(run_dir)
    conf_pct = f"{conf}/{correct} ({100 * conf / correct:.0f}%)" if correct else "-"
    calls, cost = _gen_cost(run_dir)
    k_str = f"{k_ms:.2f} ms" if k_ms else "-"
    return (f"| `{model_label}` | {prob} | {k_str} | {vs_e} | {vs_c} | {pct_sol} | "
            f"{correct}/{total} | {conf_pct} | {calls} | ${cost:.2f} |")


def build_summary(runs_dir: str, sol_path: str | None = None) -> str:
    sol = json.load(open(sol_path, encoding="utf-8")) if sol_path and os.path.exists(sol_path) else None
    rows = []
    for label, prob, rdir in LUNA_RUNS:
        row = _summarize_run(label, prob, rdir, sol)
        if row:
            rows.append(row)
    if os.path.isdir(runs_dir):
        for mkey in sorted(os.listdir(runs_dir)):
            mdir = os.path.join(runs_dir, mkey)
            if not os.path.isdir(mdir):
                continue
            for pdir in sorted(os.listdir(mdir)):
                if not pdir.startswith("L"):
                    continue
                row = _summarize_run(mkey, pdir, os.path.join(mdir, pdir), sol)
                if row:
                    rows.append(row)
    lines = [
        "# Experiment 12: Closed-Source Model Comparison (Luna Price Tier)",
        "",
        "| Model | Problem | Best Kernel | vs Eager | vs `torch.compile` | % of `T_SOL` | Correct Kernels | Predictions Confirmed | LLM Calls | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--sol", default=os.path.join(REPO, "experiments/09_luna_more_problems/results/sol.json"))
    args = ap.parse_args(argv)
    print(build_summary(args.runs_dir, args.sol), end="")


if __name__ == "__main__":
    main(sys.argv[1:])
