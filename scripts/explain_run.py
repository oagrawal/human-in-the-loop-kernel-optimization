#!/usr/bin/env python3
"""Explain an AutoComp run: one card per kernel change (Claim / Evidence / Verdict) plus a hardware header.

usage: python scripts/explain_run.py <run_dir> [--sol sol.json] [--out <file.md>]   (default: <run_dir>/explain.md)

Reads what a run already saves:
- <run_dir>/trace/trace.json, written by scripts/autocomp_trace.py: nodes, plans, latencies, outcomes;
- <run_dir>/eval_outputs/profile_*/{code_0.py,profile_0.json}: per-kernel GPU time of kept kernels (AUTOCOMP_KB_PROFILE);
- optionally sol.json (scripts/sol_bound.py): measured peaks and speed-of-light time T_SOL.

Each card:
- Claim: the plan's technique and title, plus its `Prediction:` line if there is one (AUTOCOMP_PLAN_PREDICTION=1).
- Evidence: latency against the parent, multiples of T_SOL, the largest per-kernel GPU-time changes, and the
  Nsight Compute counters of the two longest kernels when the run saved them (AUTOCOMP_KB_NCU=1).
- Verdict:
  - failed: <outcome>, if the child isn't correct;
  - refuted, if it isn't more than 3% faster;
  - confirmed, if it's faster and the named target got faster (or nothing was named);
  - inconclusive, if it's faster but the target didn't get faster, or there's no profile to check.
  - impossible, if it is correct but measured below 0.8 x T_SOL (the timing missed work or was faked).

Stdlib only. Design: docs/superpowers/specs/2026-11-22-explainability-design.md
"""
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
NOISE = 0.03  # changes within 3% of the parent's latency count as no change


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trace = _load("autocomp_trace", "scripts/autocomp_trace.py")
hw = _load("hw_facts", "autocomp/autocomp/agents/cuda/hw_facts.py")
ncu = _load("kb_ncu", "autocomp/autocomp/backend/kernelbench/kb_ncu.py")

_NUM = r"~?([\d.]+)\s*(ms|us|µs)"
# The target may contain ':' itself (C++ names like <unnamed>::kernel): it ends at the ':' before the first time.
_PRED = re.compile(r"Prediction:\s*(?P<target>[^\n]+?)\s*:\s*" + _NUM + r"\s*(?:->|→)\s*" + _NUM +
                   r"(?:\s*;\s*total\s*" + _NUM + r"\s*(?:->|→)\s*" + _NUM + r")?(?:\s*;\s*because\s*(?P<because>[^\n]*))?",
                   re.I)
_STOP = {"kernel", "kernels", "the", "op", "ops", "and", "of", "custom", "cuda", "time", "launch"}


def parse_prediction(plan):
    """None if the plan has no Prediction line; {"unparsed": True} if it has one in a form this can't read."""
    m = _PRED.search(plan or "")
    if not m:
        return {"unparsed": True} if re.search(r"Prediction:", plan or "", re.I) else None
    g = m.groups()  # target, (value, unit) x 4, because
    f = lambda v, u: None if v is None else float(v) * (1e-3 if u in ("us", "µs") else 1.0)
    return {"target": m.group("target").strip().strip("`*"), "from_ms": f(g[1], g[2]), "to_ms": f(g[3], g[4]),
            "total_from": f(g[5], g[6]), "total_to": f(g[7], g[8]), "because": (m.group("because") or "").strip()}


def _kernels(prof):
    out = {}
    for name, ms, *_ in (prof or {}).get("kernels", []):
        out[name] = out.get(name, 0.0) + float(ms)
    return out


def kernel_deltas(prof_parent, prof_child, top=3):
    """[(kernel, parent ms, child ms)], largest absolute change first."""
    p, c = _kernels(prof_parent), _kernels(prof_child)
    rows = [(k, p.get(k, 0.0), c.get(k, 0.0)) for k in set(p) | set(c)]
    rows.sort(key=lambda r: (-abs(r[2] - r[1]), r[0]))
    return rows[:top]


def _target_ms(prof, target):
    words = [w for w in re.findall(r"[a-z0-9]+", target.lower()) if len(w) >= 3 and w not in _STOP]
    ks = _kernels(prof)
    hit = [v for k, v in ks.items() if any(w in k.lower() for w in words)]
    return sum(hit) if hit else None


SOL_MARGIN = 0.8  # same default as KB_SOL_MARGIN: below 0.8 x T_SOL a latency cannot be real


def _below_sol(entry, ms):
    return bool(entry and ms and ms < SOL_MARGIN * entry["t_sol_ms"])


def verdict(parent_ms, child_ms, outcome, pred, prof_parent, prof_child):
    if not outcome.startswith("correct"):
        return "failed", outcome
    if not parent_ms or not child_ms:
        return "inconclusive", "no measured latency for the parent or the child to compare"
    if child_ms >= parent_ms * (1 - NOISE):
        return "refuted", "not faster than its parent (beyond the 3% noise band)"
    if pred and pred.get("unparsed"):
        return "inconclusive", "faster, but the plan's Prediction line could not be parsed, so it was not checked"
    if not pred:
        return "confirmed", "faster than its parent (the plan named no target to check)"
    if not prof_parent or not prof_child:
        return "inconclusive", "faster, but there is no profile of both kernels to check the predicted target"
    tp, tc = _target_ms(prof_parent, pred["target"]), _target_ms(prof_child, pred["target"])
    if tp is None:
        return "inconclusive", f"faster, but no profiled kernel matches the target '{pred['target']}'"
    if tc is None:
        return "inconclusive", (f"faster, but the predicted target ({tp:.2f} ms) no longer appears in the profile "
                                f"(fused or replaced), so whether it got faster can't be told")
    if tc < tp * (1 - NOISE):
        return "confirmed", f"faster, and the predicted target got faster ({tp:.2f} -> {tc:.2f} ms)"
    return "inconclusive", f"faster, but the predicted target did not get faster ({tp:.2f} -> {tc:.2f} ms)"


def _profiles(run_dir):
    found = {}
    for d in glob.glob(os.path.join(run_dir, "eval_outputs", "profile_*")):
        code, prof = os.path.join(d, "code_0.py"), os.path.join(d, "profile_0.json")
        if os.path.exists(code) and os.path.exists(prof):
            p = json.load(open(prof, encoding="utf-8"))
            n = os.path.join(d, "ncu_0.csv")  # AUTOCOMP_KB_NCU=1
            if os.path.exists(n):
                try:
                    p["ncu"] = ncu.parse_csv(open(n, encoding="utf-8", errors="replace").read())
                except Exception as e:  # one bad CSV must not stop the whole report
                    print(f"warning: unreadable {n}: {e!r}", file=sys.stderr)
            found[trace.norm(trace.read(code))] = p
    return found


def _key(problem):
    m = re.match(r"Prob\(kb-level(\d+), (\d+)\)", problem or "")
    return f"L{m.group(1)}_{m.group(2)}" if m else ""


def build_report(run_dir, sol=None):
    d = json.load(open(os.path.join(run_dir, "trace", "trace.json"), encoding="utf-8"))
    nodes = {n["id"]: n for n in d["nodes"]}
    profs = _profiles(run_dir)
    prof_of = lambda n: profs.get(trace.norm(n["code"])) if n else None
    key = _key(d.get("problem"))
    entry = (sol or {}).get("problems", {}).get(key)
    L = [f"# Why each kernel change worked (or didn't): {d.get('problem', '?')}", ""]
    if sol and entry:
        p = sol["peaks"]
        L += [f"GPU: {p['gpu']}. Measured DRAM {p['dram_gbps']:.0f} GB/s; dense FP32 / TF32 / FP16 "
              f"{p['fp32_tflops']:.0f} / {p['tf32_tflops']:.0f} / {p['fp16_tflops']:.0f} TFLOP/s.", "",
              f"Speed of light: T_SOL = {entry['t_sol_ms']:.3g} ms ({entry['flops'] / 1e9:.1f} GFLOP, "
              f"{entry['bytes'] / 1e6:.0f} MB, {entry['bound']}-bound).", ""]
        best = nodes.get(d.get("best"))
        if _below_sol(entry, best and best.get("latency")):
            L += [f"Best kernel {best['id']}: {best['latency']:.3g} ms is below the speed-of-light floor "
                  f"({SOL_MARGIN} x T_SOL = {SOL_MARGIN * entry['t_sol_ms']:.3g} ms): that measurement cannot be real "
                  f"(likely a timing hack), so this run has no trustworthy best kernel.", ""]
        elif best and best.get("latency"):
            L += [f"Best kernel {best['id']}: {best['latency']:.3g} ms = "
                  f"{100 * entry['t_sol_ms'] / best['latency']:.0f}% of speed of light.", ""]
    else:
        L += ["No speed-of-light file: T_SOL multiples omitted.", ""]
    path = [i for i in d.get("path", []) if nodes.get(i, {}).get("kind") != "start"]
    others = sorted((i for i, n in nodes.items() if n["kind"] != "start" and i not in path),
                    key=lambda i: [int(x) for x in i.split(".")])
    counts = {}
    cards = []
    for i in path + others:
        n = nodes[i]
        par = nodes.get(n.get("parent"))
        pred = parse_prediction(n.get("plan"))
        pp, pc = prof_of(par), prof_of(n)
        v, why = verdict(par and par.get("latency"), n.get("latency"), n["outcome"], pred, pp, pc)
        if n["outcome"].startswith("correct") and _below_sol(entry, n.get("latency")):
            v, why = "impossible", (f"measured {n['latency']:.3g} ms, below the speed-of-light floor "
                                    f"({SOL_MARGIN} x T_SOL = {SOL_MARGIN * entry['t_sol_ms']:.3g} ms): the timing "
                                    f"missed work or was faked, so the speedup is not real")
        counts[v] = counts.get(v, 0) + 1
        C = [f"### {i}: {n.get('title') or '(untitled)'}" + (" (best path)" if i in path else ""), "",
             f"**Claim.** {n.get('technique') or '(unlabeled)'}."
             + (" (The plan's Prediction line is not in the expected format.)" if pred and pred.get("unparsed") else
                f" Prediction: {pred['target']}: {pred['from_ms']:.3g} -> {pred['to_ms']:.3g} ms"
                + (f"; total {pred['total_from']:.3g} -> {pred['total_to']:.3g} ms"
                   if pred["total_to"] is not None else "")
                + (f"; because {pred['because']}" if pred["because"] else "") + "." if pred else
                " (No Prediction line in the plan.)"), ""]
        ev = []
        if par and par.get("latency") and n.get("latency"):
            ev.append(f"latency {par['latency']:.3g} -> {n['latency']:.3g} ms "
                      f"({par['latency'] / n['latency']:.2f}x vs parent {par['id']})")
            if entry:
                ev.append(f"{hw.sol_multiple(sol, key, par['latency'])} -> {hw.sol_multiple(sol, key, n['latency'])}")
        if pp and pc:
            ev.append("largest GPU-time changes: " + "; ".join(
                f"`{trace.esc(k[:60])}` {a:.2f} -> {b:.2f} ms" for k, a, b in kernel_deltas(pp, pc)))
        if pc and pc.get("ncu"):
            ev.append("counters: " + "; ".join(trace.esc(l) for l in ncu.feedback_lines(pc["ncu"], top=2)[1:]))
        C += [f"**Evidence.** " + ("; ".join(ev) if ev else "none (no measured latency)") + ".", "",
              f"**Verdict: {v}.** {why}.", ""]
        cards += C
    L += ["Verdicts: " + ", ".join(f"{k} {c}" for k, c in sorted(counts.items())) + ".", "", "## Changes", ""]
    return "\n".join(L + cards)


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    run_dir = argv[0]
    opt = {}
    for flag in ("--sol", "--out"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                sys.exit(f"{flag} needs a value\n{__doc__}")
            opt[flag] = argv[i + 1]
    sol = json.load(open(opt["--sol"])) if "--sol" in opt else None
    out = opt.get("--out") or os.path.join(run_dir, "explain.md")
    md = build_report(run_dir, sol)
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
