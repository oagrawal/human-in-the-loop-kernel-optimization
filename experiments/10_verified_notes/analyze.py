#!/usr/bin/env python3
"""Experiment 10's tables, from the runs' logs (stdlib only). Every number in the README's results comes from here.

usage: python analyze.py <runs_dir>      (runs_dir/<mode>/L2_25/: claims.jsonl, generations.jsonl, timing_check.txt,
                                          autocomp_output/metrics-iter-*.json; optional offline_explanations.jsonl)

Definitions (README):
- a step's claims: its plan's prediction, or its note (explainer claims); mode "none" has no notes, so its
  predictions stand in for them in the fidelity column. A step whose text has no parseable claims counts as one
  unverifiable claim (silence must not raise a score).
- accuracy / fidelity = verified claims / all claims, over correct steps; prediction accuracy only over optimize
  rounds (translate rounds have no prediction template).
- coverage = mean share of a faster step's saved GPU time in kernels named by verified claims.
- shuffle control: each note checked against a step from another round with a different parent; must collapse
  (reported per level: source / hardware / amount).
"""
import glob
import json
import random
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "autocomp/autocomp/backend/kernelbench"))
import kb_claims  # noqa: E402

MODES = ("none", "diff", "grounded")
TRANSLATE_ITERS = 2


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()] if Path(path).exists() else []


def score(lists):
    """(verified, total, fidelity) over a list of per-step checked-claim lists (None / [] = one unverifiable claim)."""
    v = t = 0
    for checked in lists:
        checked = checked or [{"verdict": "unverifiable"}]
        v += sum(c["verdict"] == "verified" for c in checked)
        t += len(checked)
    return v, t, (v / t if t else None)


def by_level(lists):
    """Fidelity per claim level: source / hardware / amount (a grounded explainer can copy amounts from the
    measurements, so the overall number alone would flatter it)."""
    out = {}
    for level in ("source", "hardware", "amount"):
        out[level] = score([[c for c in (checked or []) if c["level"] == level] for checked in lists
                            if any(c["level"] == level for c in (checked or []))])[2]
    return out


def tally(lists):
    out = {"verified": 0, "refuted": 0, "unverifiable": 0}
    for checked in lists:
        for c in checked or [{"verdict": "unverifiable"}]:
            out[c["verdict"]] += 1
    return out


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def timing(run):
    med = {}
    for line in open(run / "timing_check.txt") if (run / "timing_check.txt").exists() else []:
        m = re.match(r"(\S+)\s.*median\s+([\d.]+) ms", line)
        if m:
            med[m.group(1)] = float(m.group(2))
    return med


def shuffled_pairs(steps, seed=0):
    """Each step paired with a random step from another round with a different parent (>5% apart). Pairing with the
    next step (the first version) mostly paired siblings of one parent, which share most measurements."""
    rng = random.Random(seed)
    pairs = []
    for r in steps:
        others = [o for o in steps if o["iter"] != r["iter"] and abs(o["parent_ms"] - r["parent_ms"]) > 0.05 * r["parent_ms"]]
        if others:
            pairs.append((r, rng.choice(others)))
    return pairs


def mode_row(run, mode):
    recs = load(run / "claims.jsonl")
    ok = [r for r in recs if r.get("correct")]
    opt = [r for r in ok if r["iter"] > TRANSLATE_ITERS]
    pred_acc = score([r.get("prediction") for r in opt])[2]
    by_rounds = [score([r.get("prediction") for r in opt if r["iter"] in rr])[2] for rr in ((3, 4), (5, 6), (7, 8))]
    notes = [r.get("explanation") if mode != "none" else r.get("prediction") for r in (ok if mode != "none" else opt)]
    fid = score(notes)[2]
    cov = mean([r.get("coverage_explanation" if mode != "none" else "coverage_prediction") for r in ok])
    shuffle = None
    if mode != "none" and len(ok) > 1:
        shuffle = by_level([kb_claims.check_all(r.get("explanation_obj"), o["parent_meas"], o["child_meas"])
                            for r, o in shuffled_pairs(ok)])
    gens = load(run / "generations.jsonl")
    cost = sum(g.get("cost_usd") or 0 for g in gens)
    cost_expl = sum(g.get("cost_usd") or 0 for g in gens if g.get("phase") == "explanation")
    wall = sum(json.load(open(f)).get("iteration_total_s", 0) for f in glob.glob(str(run / "autocomp_output/metrics-iter-*.json")))
    t = timing(run)
    speed = (f"{t['ref'] / t['kernel']:.2f}x / {t['ref_compile'] / t['kernel']:.2f}x ({t['kernel']:.2f} ms)"
             if {"ref", "ref_compile", "kernel"} <= set(t) else "-")
    return {"mode": mode, "steps": len(recs), "correct": len(ok), "pred_acc": pred_acc, "pred_rounds": by_rounds,
            "fidelity": fid, "coverage": cov, "shuffle": shuffle, "speed": speed, "wall_min": wall / 60,
            "cost": cost, "cost_expl": cost_expl, "tally": tally(notes), "levels": by_level(notes)}


def table_a(run):
    rows = load(run / "offline_explanations.jsonl")
    if not rows:
        return ["(no offline_explanations.jsonl yet: run explain_offline.py on the `none` run)"]
    recs = [r for r in load(run / "claims.jsonl") if r.get("correct")]
    by = {"plan prediction (AutoComp)": [r.get("prediction") for r in recs if r["iter"] > TRANSLATE_ITERS]}
    cov = {"plan prediction (AutoComp)": mean([r.get("coverage_prediction") for r in recs])}
    for mode in ("diff", "grounded"):
        by[f"`{mode}`"] = [r["checked"] for r in rows if r["explainer"] == mode]
        cov[f"`{mode}`"] = mean([r.get("coverage") for r in rows if r["explainer"] == mode])
    L = ["| Explainer | Steps | Claims | Verified | Refuted | Unverifiable | Fidelity | source / hardware / amount | Coverage |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, lists in by.items():
        t = tally(lists)
        L.append(f"| {name} | {len(lists)} | {sum(t.values())} | {t['verified']} | {t['refuted']} | {t['unverifiable']} "
                 f"| {pct(score(lists)[2])} | {' / '.join(pct(x) for x in by_level(lists).values())} | {pct(cov[name])} |")
    return L


def main(runs_dir):
    runs = Path(runs_dir)
    print("### A. Explainer fidelity, same steps (the `none` run's steps)\n")
    print("\n".join(table_a(runs / "none" / "L2_25")) + "\n")
    print("### B. Search with notes\n")
    print("| Mode | Steps (correct) | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Fidelity (source / hardware / amount) "
          "| Coverage | Shuffle control (source / hardware / amount) | Best kernel vs eager / compile | Wall-clock | Cost (explanations) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for mode in MODES:
        run = runs / mode / "L2_25"
        if not (run / "claims.jsonl").exists():
            print(f"| `{mode}` | not run | | | | | | | |")
            continue
        r = mode_row(run, mode)
        print(f"| `{mode}` | {r['steps']} ({r['correct']}) | {pct(r['pred_acc'])} ({' / '.join(pct(x) for x in r['pred_rounds'])}) "
              f"| {pct(r['fidelity'])} ({' / '.join(pct(x) for x in r['levels'].values())}) | {pct(r['coverage'])} | {' / '.join(pct(x) for x in r['shuffle'].values()) if r['shuffle'] else '-'} | {r['speed']} | {r['wall_min']:.0f} min "
              f"| ${r['cost']:.2f} (${r['cost_expl']:.2f}) |")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
