#!/usr/bin/env python3
"""Experiment 11's table, from the runs' logs (stdlib only). Every number in the README's results comes from here.

usage: python analyze.py <runs_dir>     (runs_dir/<arm>/L<level>_<problem>/: claims.jsonl, generations.jsonl,
                                         timing_check.txt, autocomp_output/metrics-iter-*.json)

Metrics (README), each an exact count over the logs; "step" = one plan + its kernel, optimize rounds only (rounds 3-8:
translate rounds have no prediction):
- best kernel: timing_check.txt medians (eager, torch.compile, kernel; each in its own process)
- best per round: fastest correct kernel found up to that round (search's own measurement)
- wasted: steps whose kernel failed or was slower than its parent
- retries of refuted ideas: steps predicting a hardware mechanism that the checker had already refuted, in an earlier
  round, on a step with an overlapping source change (same change word). The control arm is never told about
  refutations, so this measures whether being told changes what the agent tries.
- prediction accuracy: verified / all claims of correct steps' predictions, per round pair
- record use: plans naming an earlier step id ("step 4.11" / "4.11 (" / "from 4.11")
- prompt tokens: mean plan-prompt size (the record makes prompts longer, the raw arm most)
- right but useless (experiment 12): correct steps with a verified hardware prediction whose kernel was no faster than
  its parent, over correct steps with a verified hardware prediction
- per mechanism (experiment 12): steps predicting each hardware mechanism, and how many of them were faster
"""
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ARMS = ("control", "raw", "explainable", "attributed", "current_raw", "current_explained", "current_explained_history",
        "current_explained_solcode", "path_unchecked", "path_checked", "tree_checked")
TRANSLATE_ITERS = 2


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()] if Path(path).exists() else []


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def accuracy(steps):
    checked = [c for s in steps for c in (s.get("prediction") or [])]
    return sum(c["verdict"] == "verified" for c in checked) / len(checked) if checked else None


def source_keys(step):
    return {c.get("change") for c in ((step.get("prediction_obj") or {}).get("source") or []) if isinstance(c, dict)}


def hardware_keys(step):
    return {c.get("mechanism") for c in ((step.get("prediction_obj") or {}).get("hardware") or []) if isinstance(c, dict)}


def retries(steps):
    """(retrying steps, steps with a hardware prediction) over optimize rounds."""
    n = hits = 0
    for s in steps:
        mech = hardware_keys(s)
        if not mech:
            continue
        n += 1
        refuted = {(k, c["key"]) for e in steps if e["iter"] < s["iter"] for c in (e.get("prediction") or [])
                   if c["level"] == "hardware" and c["verdict"] == "refuted" for k in source_keys(e)}
        hits += any((k, m) in refuted for k in source_keys(s) for m in mech)
    return hits, n


def cites_record(plan, earlier_ids):
    ids = set(re.findall(r"(?:[Ss]tep\s+|from\s+)(\d+\.\d+)|(\d+\.\d+)\s+\(", plan or ""))
    return any(i in earlier_ids for pair in ids for i in pair if i)


def timing(run):
    med = {}
    for line in open(run / "timing_check.txt") if (run / "timing_check.txt").exists() else []:
        m = re.match(r"(\S+)\s.*median\s+([\d.]+) ms", line)
        if m:
            med[m.group(1)] = float(m.group(2))
    return med


def row(run):
    recs = load(run / "claims.jsonl")
    opt = [r for r in recs if r["iter"] > TRANSLATE_ITERS]
    ok = [r for r in opt if r.get("correct")]
    wasted = sum(not r.get("correct") or r["child_ms"] > r["parent_ms"] for r in opt)
    best_by_round = []
    for it in sorted({r["iter"] for r in recs}):
        times = [r["child_ms"] for r in recs if r.get("correct") and r["iter"] <= it]
        best_by_round.append(f"{min(times):.2f}" if times else "-")
    hits, n = retries(opt)
    right = [r for r in ok if any(c["level"] == "hardware" and c["verdict"] == "verified" for c in r.get("prediction") or [])]
    useless = sum(r["child_ms"] >= r["parent_ms"] for r in right)
    cited = sum(cites_record(r["plan"], {e["step"] for e in recs if e["iter"] < r["iter"]}) for r in opt)
    gens = load(run / "generations.jsonl")
    plan_tokens = [g.get("prompt_tokens") or 0 for g in gens if g.get("phase") == "plan_generation"]
    wall = sum(json.load(open(f)).get("iteration_total_s", 0) for f in glob.glob(str(run / "autocomp_output/metrics-iter-*.json")))
    t = timing(run)
    speed = (f"{t['ref'] / t['kernel']:.2f}x / {t['ref_compile'] / t['kernel']:.2f}x ({t['kernel']:.2f} ms)"
             if {"ref", "ref_compile", "kernel"} <= set(t) else "-")
    acc = [accuracy([r for r in ok if r["iter"] in rr]) for rr in ((3, 4), (5, 6), (7, 8))]
    return [speed, " / ".join(best_by_round), f"{wasted}/{len(opt)} ({pct(wasted / len(opt) if opt else None)})",
            f"{hits}/{n} ({pct(hits / n if n else None)})", f"{useless}/{len(right)} ({pct(useless / len(right) if right else None)})",
            f"{pct(accuracy(ok))} ({' / '.join(pct(a) for a in acc)})",
            f"{cited}/{len(opt)}", f"{statistics.mean(plan_tokens) / 1000:.1f}K" if plan_tokens else "-",
            f"{wall / 60:.0f} min", f"${sum(g.get('cost_usd') or 0 for g in gens):.2f}"]


def mechanisms(run):
    """{mechanism: [steps predicting it, of those faster than the parent]} over optimize rounds."""
    out = {}
    for r in load(run / "claims.jsonl"):
        if r["iter"] > TRANSLATE_ITERS:
            for m in hardware_keys(r) - {None}:
                t = out.setdefault(m, [0, 0])
                t[0] += 1
                t[1] += bool(r.get("correct") and r["child_ms"] < r["parent_ms"])
    return out


def main(runs_dir):
    runs = Path(runs_dir)
    problems = sorted({p.name for p in runs.glob("*/L*_*") if p.is_dir() and not p.name.endswith("_gpu_lost")})
    head = ["Arm", "Best kernel vs eager / compile", "Best ms after each round", "Wasted steps", "Retries of refuted ideas",
            "Right but useless", "Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8)", "Plans citing the record", "Plan prompt", "Wall-clock", "Cost"]
    for prob in problems:
        print(f"### {prob}\n")
        print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        arms = [a for a in ARMS if (runs / a / prob / "claims.jsonl").exists()]
        for arm in arms:
            print(f"| `{arm}` | " + " | ".join(row(runs / arm / prob)) + " |")
        print(f"\nSteps predicting each hardware mechanism (optimize rounds): planned / faster than the parent\n")
        tables = {a: mechanisms(runs / a / prob) for a in arms}
        print("| Mechanism | " + " | ".join(f"`{a}`" for a in arms) + " |\n|---|" + "---|" * len(arms))
        for m in sorted({m for t in tables.values() for m in t}, key=lambda m: -sum(t.get(m, [0])[0] for t in tables.values())):
            print(f"| {m} | " + " | ".join("{} / {}".format(*tables[a].get(m, [0, 0])) for a in arms) + " |")
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
