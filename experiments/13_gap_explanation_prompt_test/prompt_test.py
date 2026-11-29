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
CONV = kc._CONV
MARK = "\nYou are improving kernel "


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


TOP = 3  # kernels shown in both blocks (--top); the search uses kb_claims.CURRENT_TOP
label = kc._label


def raw_block(meas, min_bytes, tensors):
    return kc.current_raw(meas, min_bytes, tensors, TOP)


def explained_block(meas, min_bytes, tensors, t_sol, total_ms):
    return kc.current_explained(meas, min_bytes, tensors, t_sol, total_ms, TOP)


def bases(runs, n):
    """The last n plan prompts of rounds 6-8, one per distinct kernel being improved, with that kernel's measurements."""
    out = []
    for run in runs:
        out += _bases(Path(run), n)
    return out


def strip_legacy(text):
    """Experiment 10's prompts showed Nsight Compute lines and checked notes in every mode; remove both, so the base
    prompt shows what experiments 11-12's control showed. Returns (text, where the Nsight lines were)."""
    lines, out, at, skip = text.split("\n"), [], None, None
    for line in lines:
        t = line.strip()
        if t.startswith("Nsight Compute counters for one forward call"):
            at, skip = len(out), "ncu"
            continue
        if t.startswith("Notes from earlier steps"):
            skip = "notes"
            continue
        if skip == "ncu" and " ms, DRAM " in t or skip == "notes" and t.startswith("- Step"):
            continue
        skip = None
        out.append(line)
    text = "\n".join(out)
    return text, len("\n".join(out[:at])) if at is not None else -1


def _bases(run, n):
    meas = {r["step"]: r["child_meas"] | {"total_ms": r["child_ms"]} for r in load(run / "claims.jsonl") if r.get("correct")}
    if not any(g.get("phase") == "plan_generation" and MARK.strip() in json.dumps(g.get("prompt"))
               for g in load(run / "generations.jsonl")):  # experiment 10's prompts have no record
        return _bases_legacy(run, n, meas)
    out, seen = [], set()
    for g in reversed(load(run / "generations.jsonl")):
        if g.get("phase") != "plan_generation":
            continue
        text = g["prompt"][0]["content"] if isinstance(g["prompt"], list) else g["prompt"]
        m, ph = re.search(r"You are improving kernel (\S+),", text), re.search(r"phase (\d+) out of", text)
        if m and ph and int(ph.group(1)) >= 6 and m.group(1) not in seen and m.group(1) in meas:
            seen.add(m.group(1))
            out.append((f"{run.parent.name}:{m.group(1)}", text, meas[m.group(1)], text.find(MARK)))
        if len(out) == n:
            break
    return out


def _bases_legacy(run, n, meas):
    out, seen = [], set()
    for g in reversed(load(run / "generations.jsonl")):
        if g.get("phase") != "plan_generation":
            continue
        text = g["prompt"][0]["content"] if isinstance(g["prompt"], list) else g["prompt"]
        ph = re.search(r"phase (\d+) out of", text)
        step = next((st for st, m in meas.items() if m.get("code") and m["code"].strip() in text), None)
        if ph and int(ph.group(1)) >= 6 and step and step not in seen:
            seen.add(step)
            text, at = strip_legacy(text)
            out.append((f"{run.name}:{step}", text, meas[step], at))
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


# ---- L2 #26: plans that fuse the add / activation into the transposed convolution (its output never written), read
# from the plan's text before its JSON; built while hand-checking samples (README), so it reports the reported numbers.
FUSE_26 = re.compile(r"(fuse|merge|fold|combine)[^.]{0,60}(transposed?[- ]convolution|transpose[- ]conv|convolution|"
                     r"conv(transpose)?3d|deconv)[^.]{0,60}(with|and|into)[^.]{0,30}(post|epilogue|activation|residual|bias|"
                     r"pointwise|elementwise)|(fuse|move|apply)[^.]{0,40}post[^.]{0,40}(into|in) (the )?(transposed[- ])?"
                     r"(convolution|conv)|(replace|eliminate)[^.]{0,60}(cudnn|convolution)[^.]{0,120}(one|single)[^.]{0,20}"
                     r"(custom|tiled|cuda|tensor core|kernel)|never (materializ|writ)|(avoid|stop|eliminate)[^.]{0,40}"
                     r"(materializ|convolution intermediate|round trip)|accumulator epilogue|epilogue of (the )?(transposed )?conv",
                     re.I)


def fuses_26(plan):
    return bool(FUSE_26.search((plan or "").split("```")[0]))


def ask(client, prompt, settings):
    r = client.responses.create(input=[{"role": "user", "content": prompt}], **settings)
    u = r.usage
    return {"plan": r.output_text, "in": u.input_tokens, "out": u.output_tokens}


# ---- L3 #43 (attention): the move that attacks each kernel's bottleneck, fixed before the run (README)
#   most GPU time in compute-side kernels (SM above DRAM) with idle Tensor Cores: use Tensor Cores (TF32)
#   otherwise, with separate softmax / elementwise passes over the attention matrix: fuse the attention
# The second half of FUSE_ATT was added after reading plans (README): the first half missed common wordings
# ("scaled-dot-product", "fuse the complete causal attention", "merge scaling, masking and softmax").
FUSE_ATT = re.compile(r"flash|online softmax|never (materializ|writ)|without (materializ|writ)[^.]{0,40}(attention|score|"
                      r"probabilit)|fused (causal )?attention|fuse[^.]{0,80}(mask|softmax|scal)[^.]{0,80}(softmax|matmul|"
                      r"gemm|kernel|@|bmm|p ?v)|fmha|scaled_dot_product_attention|single kernel[^.]{0,60}(attention|softmax)"
                      r"|scaled[-_ ]dot[-_ ]product|fuse[sd]?[^.]{0,40}(complete |whole |full |entire )?(causal )?attention|"
                      r"(one|single) (custom )?(fused )?(cuda )?(streaming )?(causal[- ])?attention kernel|streaming (causal )?"
                      r"attention|(merge|fuse|combine)[^.]{0,60}(scal|mask)[^.]{0,80}softmax", re.I)
PROJ = re.compile(r"sgemm|linear|projection|c_attn|c_proj|qkv|gemm|matmul|matrix multipl|attention", re.I)


def target_of(meas):
    rows = kc._ncu_rows(meas)
    total = sum(r.get("ms") or 0 for r in rows)
    fp32 = sum(r["ms"] for r in rows if (r.get("tensor_pct") or 0) < 5 and (r.get("sm_pct") or 0) > (r.get("dram_pct") or 0))
    if total and fp32 >= 0.5 * total:
        return "tensor_cores"
    return "fuse_attention" if any(re.search(r"softmax", r["name"], re.I) for r in rows) else None


def moves(plan):
    """The L3 #43 moves a plan makes: fuse_attention (text) and tensor_cores (its prediction claims Tensor Core code or
    use, on a matrix multiply / projection)."""
    head, obj = (plan or "").split("```")[0], kc.parse(plan) or {}
    out = set()
    if FUSE_ATT.search(head):
        out.add("fuse_attention")
    tc = any(isinstance(c, dict) and c.get("change") == "tensor_core_code" for c in obj.get("source") or []) or any(
        isinstance(c, dict) and c.get("mechanism") == "tensor_cores_up" for c in obj.get("hardware") or [])
    if tc and PROJ.search(json.dumps(obj) + head):
        out.add("tensor_cores")
    return out


# ---- L2 #25 (conv + min + tanh): right moves cut avoidable DRAM traffic, fixed before the run (README). Read from the
# plan's prediction (the kernels it says it fuses or removes), not its wording: a text rule misread FP16 plans.
#   fuse: fuse / remove the convolution kernel (min / tanh done inside the convolution)
#   layout: fuse / remove a layout-conversion kernel (the PyTorch copy, cuDNN convertTensor)
_CONV_K = re.compile(r"cutlass|cudnn::Kernel|fprop|implicit|conv2d|convolution|conv\b|conv_|F\.conv", re.I)
_LAYOUT_K = re.compile(r"convertTensor|direct_copy|copy|conversion", re.I)


def moves_25(plan):
    out = set()
    for c in (kc.parse(plan) or {}).get("source") or []:
        if not isinstance(c, dict):
            continue
        named = " ".join(k for k in c.get("kernels") or [] if isinstance(k, str)) + " " + str(c.get("detail") or "")
        if c.get("change") in ("fused", "removed_kernel") and _CONV_K.search(named) and "convertTensor" not in named:
            out.add("fuse")
        if c.get("change") in ("fused", "removed_kernel", "layout_change") and _LAYOUT_K.search(named):
            out.add("layout")
    return out


def run_test(a):
    settings = {"model": a.model, "max_output_tokens": 60000, "reasoning": {"effort": a.effort}}
    sol = json.load(open(a.sol))["problems"][a.problem]
    out = Path(a.out or Path(__file__).parent / f"runs/{a.problem}/{a.model}_{a.effort}"); out.mkdir(parents=True, exist_ok=True)
    jobs, target = [], {}
    tensors = [(t.rsplit("=", 1)[0], float(t.rsplit("=", 1)[1])) for t in a.tensor] or [(a.intermediate, a.bytes_intermediate)]
    for step, text, meas, i in bases(a.run, a.kernels):
        blocks = {"control": "", "raw": raw_block(meas, sol["bytes"], tensors),
                  "explained": explained_block(meas, sol["bytes"], tensors, sol["t_sol_ms"], meas["total_ms"])}
        target[step] = "cut_traffic" if a.problem == "L2_25" else target_of(meas)
        for v in a.variants:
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
            f.write(json.dumps({"kernel": st, "variant": v, "sample": s, "target": target[st]} | r) + "\n"); f.flush()
    summarize(out)


PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-6.2-sol": (2.00, 10.00)}  # USD / 1M in, out


def summarize(out):
    rows = [r for r in load(Path(out) / "plans.jsonl") if "plan" in r]
    if any(r.get("target") == "cut_traffic" for r in rows):
        return summarize_25(out, rows)
    if any(r.get("target") for r in rows):
        return summarize_targets(out, rows)
    pin, pout = PRICE.get(Path(out).name.rsplit("_", 1)[0], (0, 0))
    cost = sum(r["in"] * pin + r["out"] * pout for r in rows) / 1e6
    print(f"{len(rows)} plans, ~${cost:.2f} (uncached price)\n")
    print("| Version | Plans | Fuse into the convolution | Target the convolution (any) | Only the elementwise kernel |"
          " No prediction |\n|---|---|---|---|---|---|")
    for v in VARIANTS:
        x = [r["plan"] for r in rows if r["variant"] == v]
        if x:
            c, n = [classify(p) for p in x], len(x)
            print(f"| `{v}` | {n} | {sum(map(fuses_26, x))} ({100 * sum(map(fuses_26, x)) / n:.0f}%) | "
                  + " | ".join(f"{c.count(k)} ({100 * c.count(k) / n:.0f}%)" for k in ("conv", "elementwise", "none")) + " |")


def summarize_targets(out, rows):
    pin, pout = PRICE.get(Path(out).name.rsplit("_", 1)[0], (0, 0))
    print(f"{len(rows)} plans, ~${sum(r['in'] * pin + r['out'] * pout for r in rows) / 1e6:.2f} (uncached price)\n")
    print("| Kernel type (right move) | Version | Plans | Right move | Other move | Neither |\n|---|---|---|---|---|---|")
    for tgt in ("fuse_attention", "tensor_cores"):
        other = "tensor_cores" if tgt == "fuse_attention" else "fuse_attention"
        for v in VARIANTS:
            m = [moves(r["plan"]) for r in rows if r["target"] == tgt and r["variant"] == v]
            if m:
                n = len(m)
                right, oth = sum(tgt in x for x in m), sum(other in x and tgt not in x for x in m)
                print(f"| {tgt} | `{v}` | {n} | {right} ({100 * right / n:.0f}%) | {oth} | {n - right - oth} |")


def summarize_25(out, rows):
    pin, pout = PRICE.get(Path(out).name.rsplit("_", 1)[0], (0, 0))
    print(f"{len(rows)} plans, ~${sum(r['in'] * pin + r['out'] * pout for r in rows) / 1e6:.2f} (uncached price)\n")
    print("| Version | Plans | Right move (either) | Remove a layout conversion | Fuse into the convolution | Neither |"
          "\n|---|---|---|---|---|---|")
    for v in VARIANTS:
        m = [moves_25(r["plan"]) for r in rows if r["variant"] == v]
        if not m:
            continue
        n = len(m)
        k = sum(bool(x) for x in m)
        print(f"| `{v}` | {len(m)} | {k} ({100 * k / n:.0f}%) | {sum('layout' in x for x in m)} | {sum('fuse' in x for x in m)} "
              f"| {len(m) - k} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", default=[str(REPO / "experiments/12_time_attributed_record/runs/control/L2_26_seed12")])
    p.add_argument("--sol", default=str(REPO / "experiments/11_explainable_record/results/sol_mew2.json"))
    p.add_argument("--problem", default="L2_26")
    p.add_argument("--out")
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--effort", default="high")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--kernels", type=int, default=5)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--bytes-intermediate", type=float, default=128 * 64 * 32 ** 3 * 4)  # L2 #26's conv output, fp32
    p.add_argument("--intermediate", default="the convolution's output")
    p.add_argument("--tensor", action="append", default=[], help="NAME=BYTES, repeatable (replaces --intermediate)")
    p.add_argument("--summarize")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    a = p.parse_args()
    TOP = a.top
    summarize(a.summarize) if a.summarize else run_test(a)
