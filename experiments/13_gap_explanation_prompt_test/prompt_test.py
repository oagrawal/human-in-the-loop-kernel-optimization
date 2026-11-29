#!/usr/bin/env python3
"""Experiment 13 (prompt test, no GPU): does explaining *why the current kernel is slow* change what the agent plans?

Takes real late-round plan prompts from a finished run (default: experiment 12's control, seed 12, L2 #26) and asks
the same model for plans under three versions of each prompt, which differ only in one block placed before the record:
  control    nothing added (the prompt as it was)
  raw        the current kernel's measured numbers: per-kernel time, DRAM / SM % of peak, DRAM bytes, total bytes,
             and the size of the convolution's output
  explained  the same numbers as a short checked explanation: what limits each kernel, and where the bytes above the
             minimum go
Every prompt already states the minimum DRAM traffic and T_SOL (hardware facts). Plans are classified by the kernels
their prediction names and by their text (see classify()); every plan is saved for hand reading.

usage (mew2, needs ~/.openai_env sourced):
  python prompt_test.py --model gpt-6.1-terra --effort low [--run <run_dir>] [--out <dir>] [--kernels 5] [--samples 8]
  python prompt_test.py --dry          (writes blocks.md only: the added text, no API calls)
  python prompt_test.py --summarize <out_dir>
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "autocomp/autocomp/backend/kernelbench"))
import kb_claims as kc  # noqa: E402

VARIANTS = ("control", "raw", "explained")
CONV = re.compile(r"xmma|cudnn|dgrad|implicit_gemm|conv", re.I)
MARK = "\nYou are improving kernel "


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def label(name):
    return "the cuDNN convolution" if CONV.search(name) else kc._short(name)


def gb(x):
    return f"{x / 1e9:.2f} GB"


def kernels(meas, top=3):
    return sorted(kc._ncu_rows(meas), key=lambda r: -(r.get("ms") or 0))[:top]


def raw_block(meas, min_bytes, inter_bytes):
    total = sum(r.get("dram_bytes") or 0 for r in kc._ncu_rows(meas))
    L = ["Nsight Compute counters of this program (one forward call):"]
    L += [f"- {kc._short(r['name'])}: {r['ms']:.2f} ms, DRAM {r['dram_pct']:.0f}% of peak, SM {r['sm_pct']:.0f}% of peak, "
          f"DRAM traffic {gb(r['dram_bytes'])}" for r in kernels(meas)]
    L.append(f"- whole program: DRAM traffic {gb(total)}")
    L.append(f"Tensor sizes: the convolution's output is {gb(inter_bytes)}; minimum DRAM traffic {gb(min_bytes)}.")
    return "\n".join(L)


def explained_block(meas, min_bytes, inter_bytes, t_sol, total_ms):
    total = sum(r.get("dram_bytes") or 0 for r in kc._ncu_rows(meas))
    L = [f"Why this program takes {total_ms / t_sol:.1f}x the speed-of-light time (checked against Nsight Compute):"]
    for r in kernels(meas, 2):
        d, s = r["dram_pct"], r["sm_pct"]
        if max(d, s) >= kc.BOUND_PCT and d >= s:
            why = f"memory-bound (DRAM at {d:.0f}% of peak): it can only get faster by moving fewer bytes"
        elif max(d, s) >= kc.BOUND_PCT:
            why = f"compute-bound (SM at {s:.0f}% of peak): it can only get faster by doing less or cheaper math"
        else:
            why = f"neither memory ({d:.0f}%) nor compute ({s:.0f}%) is near peak"
        name = f"{label(r['name'])} ({kc._short(r['name'])})" if CONV.search(r["name"]) else kc._short(r["name"])
        L.append(f"- {name} takes {r['ms']:.2f} ms: {why}.")
    extra = total - min_bytes
    L.append(f"- The program moves {gb(total)} through DRAM; the minimum is {gb(min_bytes)} (inputs, weights and the "
             f"output, each once). The extra {gb(extra)} is mostly the convolution's output ({gb(inter_bytes)}): one "
             f"kernel writes it to DRAM and the next reads it back ({gb(2 * inter_bytes)}).")
    return "\n".join(L)


def bases(run, n):
    """The last n plan prompts of rounds 6-8, one per distinct kernel being improved, with that kernel's measurements."""
    meas = {r["step"]: r["child_meas"] | {"total_ms": r["child_ms"]} for r in load(run / "claims.jsonl") if r.get("correct")}
    out, seen = [], set()
    for g in reversed(load(run / "generations.jsonl")):
        if g.get("phase") != "plan_generation":
            continue
        text = g["prompt"][0]["content"] if isinstance(g["prompt"], list) else g["prompt"]
        m, ph = re.search(r"You are improving kernel (\S+),", text), re.search(r"phase (\d+) out of", text)
        if m and ph and int(ph.group(1)) >= 6 and m.group(1) not in seen and m.group(1) in meas:
            seen.add(m.group(1))
            out.append((m.group(1), text, meas[m.group(1)]))
        if len(out) == n:
            break
    return out


def classify(plan):
    """conv: the prediction names the convolution's kernel, or the text proposes doing the add / activation inside or
    in place of the convolution. elementwise: names only other kernels. none: no parseable prediction."""
    obj = kc.parse(plan) or {}
    named = [(obj.get("amount") or {}).get("kernel") or ""]
    named += [c.get("kernel") or "" for c in obj.get("hardware") or [] if isinstance(c, dict)]
    named += [k for c in obj.get("source") or [] if isinstance(c, dict) for k in c.get("kernels") or []]
    named = [n for n in named if isinstance(n, str) and n]
    fuse = re.search(r"(fuse|fold|merge|move|apply|compute)[^.]{0,80}(into|inside|within|in the epilogue of)[^.]{0,30}"
                     r"(conv|convolution|implicit.gemm)|custom (transposed )?(3d )?conv|own (transposed )?conv|"
                     r"implicit.gemm (kernel|implementation)|replace (the )?(cudnn|convolution)", plan or "", re.I)
    if fuse or any(CONV.search(n) for n in named):
        return "conv"
    return "elementwise" if named else "none"


def ask(client, prompt, settings):
    r = client.responses.create(input=[{"role": "user", "content": prompt}], **settings)
    u = r.usage
    return {"plan": r.output_text, "in": u.input_tokens, "out": u.output_tokens}


def run_test(a):
    settings = {"model": a.model, "max_output_tokens": 60000, "reasoning": {"effort": a.effort}}
    sol = json.load(open(a.sol))["problems"][a.problem]
    out = Path(a.out or Path(__file__).parent / f"runs/{a.problem}/{a.model}_{a.effort}"); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for step, text, meas in bases(Path(a.run), a.kernels):
        blocks = {"control": "", "raw": raw_block(meas, sol["bytes"], a.bytes_intermediate),
                  "explained": explained_block(meas, sol["bytes"], a.bytes_intermediate, sol["t_sol_ms"], meas["total_ms"])}
        i = text.find(MARK)
        for v in VARIANTS:
            prompt = text if not blocks[v] else text[:i] + "\n" + blocks[v] + "\n" + text[i:]
            jobs += [(step, v, s, blocks[v], prompt) for s in range(a.samples)]
    with open(out / "blocks.md", "w") as f:  # what was added, for reading
        for step, v, s, block, _ in jobs:
            if s == 0 and block:
                f.write(f"## kernel {step}, {v}\n\n```\n{block}\n```\n\n")
    if a.dry:
        return print(open(out / "blocks.md").read())
    from openai import OpenAI
    client = OpenAI(timeout=1800)
    with cf.ThreadPoolExecutor(32) as pool, open(out / "plans.jsonl", "a") as f:
        futs = {pool.submit(ask, client, p, settings): (st, v, s) for st, v, s, _, p in jobs}
        for fu in cf.as_completed(futs):
            st, v, s = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)}
            f.write(json.dumps({"kernel": st, "variant": v, "sample": s} | r) + "\n"); f.flush()
    summarize(out)


PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00)}  # USD / 1M in, out


def summarize(out):
    rows = [r for r in load(Path(out) / "plans.jsonl") if "plan" in r]
    pin, pout = PRICE.get(Path(out).name.rsplit("_", 1)[0], (0, 0))
    cost = sum(r["in"] * pin + r["out"] * pout for r in rows) / 1e6
    print(f"{len(rows)} plans, ~${cost:.2f} (uncached price)\n")
    print("| Version | Plans | Target the convolution | Only the elementwise kernel | No prediction |\n|---|---|---|---|---|")
    for v in VARIANTS:
        c = [classify(r["plan"]) for r in rows if r["variant"] == v]
        n = len(c) or 1
        print(f"| `{v}` | {len(c)} | " + " | ".join(f"{c.count(k)} ({100 * c.count(k) / n:.0f}%)"
                                                     for k in ("conv", "elementwise", "none")) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(REPO / "experiments/12_time_attributed_record/runs/control/L2_26_seed12"))
    p.add_argument("--sol", default=str(REPO / "experiments/11_explainable_record/results/sol_mew2.json"))
    p.add_argument("--problem", default="L2_26")
    p.add_argument("--out")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", default="high")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--kernels", type=int, default=5)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--bytes-intermediate", type=float, default=128 * 64 * 32 ** 3 * 4)  # L2 #26's conv output, fp32
    p.add_argument("--summarize")
    a = p.parse_args()
    summarize(a.summarize) if a.summarize else run_test(a)
