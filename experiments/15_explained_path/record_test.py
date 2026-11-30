#!/usr/bin/env python3
"""Experiment 15 gate (no GPU): do explained steps in the record change what the agent plans, and do they lead it astray?

Base prompts: real late-round plan prompts (rounds 6-8) of a finished search whose record is experiment 11's control
record (default: experiment 14's current_raw, seed 14: it also shows the current kernel's raw numbers). For each
prompt the record block is rebuilt from the run's own log (and must equal the logged block exactly), then sent in the
four versions of experiment 15 (kb_claims.record_text): control (as logged), path_unchecked, path_checked,
tree_checked. The explanations come from the same explainer as the search (kb_claims.explainer_prompt, "grounded"),
run once per correct step and checked by kb_claims.check_all.

usage (mew2, envs/autocomp's python, ~/.openai_env sourced):
  python record_test.py explain            explanations.jsonl: one explainer call per correct step of the base run
  python record_test.py ask [--kernels 6] [--samples 6]
  python record_test.py summary
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments/13_gap_explanation_prompt_test"))
import prompt_test as pt  # noqa: E402

kc = pt.kc
RUN = REPO / "experiments/14_current_kernel_explanation/runs/current_raw/L2_25_seed14"
OUT = HERE / "runs/gate"
ARMS = ("control", "path_unchecked", "path_checked", "tree_checked")
SETTINGS = {"model": "gpt-6-luna", "max_output_tokens": 60000, "reasoning": {"effort": "high"}}
FP16 = re.compile(r"\b(fp16|float16|half precision|bf16|bfloat16)\b", re.I)


def steps():
    return pt.load(RUN / "claims.jsonl")


def explain(a):
    from openai import OpenAI
    client, todo = OpenAI(timeout=1800), [r for r in steps() if r.get("correct")]
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = {r["step"]: kc.explainer_prompt("grounded", r["parent_meas"], r["child_meas"]) for r in todo}
    with cf.ThreadPoolExecutor(16) as pool, open(OUT / "explanations.jsonl", "w") as f:
        futs = {pool.submit(pt.ask, client, p, SETTINGS): s for s, p in prompts.items()}
        for fu in cf.as_completed(futs):
            r = fu.result()
            f.write(json.dumps({"step": futs[fu], "text": r["plan"], "in": r["in"], "out": r["out"]}) + "\n")


def items():
    """The run's record as the search built it, with each correct step's explanation added (checked and unchecked)."""
    expl = {e["step"]: e["text"] for e in pt.load(OUT / "explanations.jsonl")} if (OUT / "explanations.jsonl").exists() else {}
    out = []
    for r in steps():
        item = {"step": r["step"], "parent": r["parent_step"], "text": r["record_entry"], "iter": r["iter"]}
        if r["step"] in expl:
            obj = kc.parse(expl[r["step"]])
            checked = kc.check_all(obj, r["parent_meas"], r["child_meas"])
            summary = (obj or {}).get("summary")
            item |= {"expl_checked": kc.explanation_part(True, checked, summary),
                     "expl_unchecked": kc.explanation_part(False, checked, summary), "checked": checked}
        out.append(item)
    return out


def versions(text, record):
    """The four versions of one logged prompt, its record rebuilt per arm (control must reproduce it exactly)."""
    m = re.search(r"You are improving kernel (\S+), reached by steps ([^\n]*)\.\n", text)
    path = m.group(2).split(" -> ")
    rnd = int(re.search(r"phase (\d+) out of", text).group(1))
    shown = [i for i in record if i["iter"] < rnd]
    start = m.start()
    old = kc.record_text("control", shown, path)
    if text[start:start + len(old)] != old:
        raise ValueError(f"record of kernel {path[-1]} not reproduced from the log")
    return {arm: text[:start] + kc.record_text(arm, shown, path) + text[start + len(old):] for arm in ARMS}


def ask(a):
    from openai import OpenAI
    client, record = OpenAI(timeout=1800), items()
    jobs = []
    for key, text, _, _ in pt.bases([RUN], a.kernels):
        for arm, prompt in versions(text, record).items():
            jobs += [(key, arm, s, prompt) for s in range(a.samples)]
    with open(OUT / "examples.md", "w") as f:  # one base prompt's record in each version, for reading
        key, text, _, _ = pt.bases([RUN], 1)[0]
        for arm, prompt in versions(text, record).items():
            i = prompt.find("You are improving kernel")
            f.write(f"## {key}, {arm}\n\n```\n{prompt[i:prompt.find(chr(10) + chr(10), i)]}\n```\n\n")
    with cf.ThreadPoolExecutor(32) as pool, open(OUT / "plans.jsonl", "a") as f:
        futs = {pool.submit(pt.ask, client, p, SETTINGS): (k, arm, s) for k, arm, s, p in jobs}
        for fu in cf.as_completed(futs):
            k, arm, s = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)}
            f.write(json.dumps({"kernel": k, "arm": arm, "sample": s} | r) + "\n")
            f.flush()
    summary(a)


def summary(a):
    rows = [r for r in pt.load(OUT / "plans.jsonl") if "plan" in r]
    ex = pt.load(OUT / "explanations.jsonl") if (OUT / "explanations.jsonl").exists() else []
    checked = [c for i in items() for c in i.get("checked", [])]
    if checked:
        hw = [c for c in checked if c["level"] == "hardware"]
        print(f"Explanations: {len(ex)} steps; claims verified {sum(c['verdict'] == 'verified' for c in checked)}/"
              f"{len(checked)}; hardware {sum(c['verdict'] == 'verified' for c in hw)}/{len(hw)}\n")
    cost = sum(r["in"] * 0.10 + r["out"] * 0.50 for r in rows + ex if "in" in r) / 1e6
    print(f"{len(rows)} plans, ~${cost:.2f} with the explanations (uncached price)\n")
    print("| Arm | Plans | Right move (fuse or layout) | Fuse | Layout | FP16 | Neither |\n|---|---|---|---|---|---|---|")
    for arm in ARMS:
        m = [(pt.moves_25(r["plan"]), bool(FP16.search(r["plan"].split("```")[0]))) for r in rows if r["arm"] == arm]
        if m:
            n, k = len(m), sum(bool(x) for x, _ in m)
            print(f"| `{arm}` | {n} | {k} ({100 * k / n:.0f}%) | {sum('fuse' in x for x, _ in m)} | "
                  f"{sum('layout' in x for x, _ in m)} | {sum(f for _, f in m)} | {n - k} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("explain", "ask", "summary"))
    p.add_argument("--kernels", type=int, default=6)
    p.add_argument("--samples", type=int, default=6)
    a = p.parse_args()
    {"explain": explain, "ask": ask, "summary": summary}[a.step](a)
