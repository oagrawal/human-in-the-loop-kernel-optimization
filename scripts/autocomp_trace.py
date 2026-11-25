"""Turn one AutoComp beam-search run into a readable optimization trace.

usage: python3 scripts/autocomp_trace.py <run_dir> [--out <dir>]
  <run_dir>  an AutoComp output folder (has candidates-iter-*/), or a folder holding one as autocomp_output/.
             Eval files (KernelBench output per kernel) are read from <run_dir>/eval_outputs/ if present
             (any nesting), or from --eval <dir>.
  --out      where to write trace.md, trace.json and step_<k>.diff (default: <run_dir>/trace)

What it reports, for every kernel the search generated: its parent, the menu technique the agent *says* it
applied (parsed from its plan: a claim, not verified), outcome, latency and speedup over its parent. Then the
best real-CUDA kernel's path from the PyTorch reference, step by step, with code diffs.
Speedups are against the PyTorch reference timed by the same eval on the same GPU during this run.
Stdlib only, Python >= 3.6 (runs on TACC login nodes).
"""
import ast, difflib, glob, json, os, re, statistics, sys

# ---------------------------------------------------------------- reading AutoComp's files


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def outer_field(text, name, next_name):
    """Outermost candidate's raw string field from a CodeCandidate repr. Its fields come last (parents print first)."""
    start = text.rfind("\n%s='''" % name)
    if start < 0:
        return None
    start += len("\n%s='''" % name)
    end = text.find("''',\n%s=" % next_name, start)
    return text[start:end].replace("\\'", "'") if end >= 0 else None


def norm(code):
    return "\n".join(l.rstrip() for l in (code or "").strip().splitlines())


def load_result(path):
    """eval-results code_<i>_result.txt is JSON: {"correct": bool, "latency": ms}."""
    try:
        return json.loads(read(path))
    except (OSError, ValueError):
        return {"correct": False}


def menu_from_prompt(prompt):
    m = re.search(r"<optimizations>:\s*\n(.*?)(?:\n\s*\n|$)", prompt, re.S)
    if not m:
        return None
    items = {}
    for line in m.group(1).splitlines():
        mm = re.match(r"\s*(\d+)\.\s+(.*\S)", line)
        if mm:
            items[int(mm.group(1))] = mm.group(2)
    return items


GENERIC = re.compile(r"^(optimization plan|plan|plan for optimization|selected optimization|optimization strategy|"
                     r"inefficiency analysis|analysis|optimized code|rationale.*)[:.]?$", re.I)


def plan_title(plan):
    """First informative heading / bold line / sentence of a plan."""
    for line in (plan or "").splitlines():
        t = re.sub(r"[#*`_]", "", line).strip()
        t = re.sub(r"^(selected optimization|optimization strategy|plan)\s*[:\-]\s*", "", t, flags=re.I).strip()
        if t and not GENERIC.match(t):
            return (t[:117] + "...") if len(t) > 120 else t
    return ""


def technique(plan, menu):
    """Menu item the plan claims to apply: by number ('Optimization 14', '15. ...') or by name. None if unclear."""
    if not menu:
        return None
    head = "\n".join((plan or "").splitlines()[:15])
    low = head.lower()
    named = [(low.find(v.lower()[:50]), v) for v in menu.values() if v.lower()[:50] in low]
    if named:
        return min(named)[1]
    for pat in (r"optimization\s*#?\s*(\d+)\b", r"#\s*(\d+)\b", r"^[\s*`>-]*(?:selected optimization:?\s*)?\**`?(\d+)\.\s",
                r"selected optimization:?\**\s*`?(\d+)\."):
        m = re.search(pat, head, re.I | re.M)
        if m and int(m.group(1)) in menu:
            return menu[int(m.group(1))]
    return None


# ---------------------------------------------------------------- KernelBench eval outputs


def eval_outputs(eval_dir):
    """normalized code -> KernelBench output text. Handles kb_eval_*/code_<i>.py + output_<i>.txt and flat copies."""
    found = {}
    if not eval_dir or not os.path.isdir(eval_dir):
        return found
    for code_f in sorted(glob.glob(os.path.join(eval_dir, "**", "*.py"), recursive=True)):
        base = os.path.basename(code_f)
        if base.startswith("code_"):
            out_f = os.path.join(os.path.dirname(code_f), "output_%s.txt" % base[5:-3])
        elif base.endswith("_code.py"):
            out_f = code_f[:-len("_code.py")] + "_output.txt"
        else:
            continue
        if os.path.exists(out_f):
            found[norm(read(code_f))] = read(out_f)
    return found


def outcome(code, out, result):
    """Same categories as experiments/02_autocomp_qwen36_pilot/summarize.py."""
    if out is None:
        return "correct (real CUDA)" if result.get("correct") and compiles_cuda(code) else (
            "correct, but CUDA never compiled (PyTorch only)" if result.get("correct") else "failed (no eval output)")
    if m := re.search(r"'hack': '([^']+)'", out):  # KB_ANTIHACK rejection (experiment 06)
        return "hack: " + m.group(1)
    if "Static check failed" in out:
        return "static check: no CUDA kernel" if "Missing __global__" in out else "static check: other"
    if "runtime_stats={'mean':" in out and "correctness=True" in out:
        return "correct (real CUDA)" if compiles_cuda(code) else "correct, but CUDA never compiled (PyTorch only)"
    if "Error building extension" in out or "compiled=False" in out:
        return "build / load failed"
    if "correctness=False" in out:
        return "wrong output or runtime error"
    return "eval crashed or timed out"


def compiles_cuda(code):
    # KernelBench's static check only looks for `__global__`; require that the CUDA is actually compiled.
    return bool(re.search(r"load_inline\s*\(|cpp_extension\.load\s*\(", code or ""))


def ref_times(outputs):
    """Median eager / torch.compile time of the PyTorch reference over all evals in this run (ms)."""
    def med(pat):
        v = [float(m) for o in outputs for m in re.findall(pat, o)]
        return statistics.median(v) if v else None
    return (med(r"PyTorch Reference Eager exec time: ([0-9.]+) ms"),
            med(r"PyTorch Reference torch.compile time: ([0-9.]+) ms"))


# ---------------------------------------------------------------- building the tree


def build(ac):
    meta = json.loads(read(os.path.join(ac, "run_metadata.json"))) if os.path.exists(os.path.join(ac, "run_metadata.json")) else {}
    n_plans = int(meta.get("num_plan_candidates", 0)) or None
    translate_iters = int(meta.get("translate_iters", 0))
    iters = sorted(int(d.rsplit("-", 1)[1]) for d in glob.glob(os.path.join(ac, "candidates-iter-*")))
    nodes, by_code, beams = [], {}, {}

    def add(node):
        nodes.append(node)
        by_code.setdefault(norm(node["code"]), node)
        return node

    # iteration 0: the starting code (PyTorch reference)
    root_txt = read(os.path.join(ac, "candidates-iter-0", "candidate_0.txt"))
    r0 = load_result(os.path.join(ac, "eval-results-iter-0", "code_0_result.txt"))
    add({"id": "0", "iter": 0, "parent": None, "kind": "start", "plan": None, "title": "PyTorch reference",
         "technique": None, "code": outer_field(root_txt, "code", "score"), "correct": r0.get("correct", True),
         "latency": r0.get("latency")})

    def beam_of(k):
        if k not in beams:
            files = sorted(glob.glob(os.path.join(ac, "candidates-iter-%d" % k, "candidate_*.txt")),
                           key=lambda f: int(re.search(r"candidate_(\d+)", f).group(1)))
            beams[k] = [by_code.get(norm(outer_field(read(f), "code", "score"))) for f in files]
        return beams[k]

    for k in [i for i in iters if i > 0]:
        gen_code, gen_plan = os.path.join(ac, "generated-code-iter-%d" % k), os.path.join(ac, "generated-plans-iter-%d" % k)
        impls = []
        # file names carry the model name ("default" for our vLLM server, e.g. "gpt-6.2-sol" for OpenAI)
        for f in glob.glob(os.path.join(gen_code, "impl_*.txt")):
            m = re.search(r"impl_(\d+)_(\d+)_(.+)_(\d+)\.txt$", f)
            if m and not f.endswith("_full.txt"):
                impls.append((int(m.group(2)), int(m.group(4)), int(m.group(1)), f, m.group(3)))
        impls.sort()
        parents = beam_of(k - 1)
        for i, (j, ci, p, f, model) in enumerate(impls):
            per = n_plans or max(1, sum(1 for x in impls if x[2] == p))
            n = j - p * per if n_plans else j
            plan_f = os.path.join(gen_plan, "plan_parent%d_%s_%d.txt" % (p, model, n))
            prompt_f = os.path.join(gen_plan, "prompt_parent%d_%s_%d.txt" % (p, model, n))
            plan = read(plan_f) if os.path.exists(plan_f) else ""
            menu = menu_from_prompt(read(prompt_f)) if os.path.exists(prompt_f) else None
            res = load_result(os.path.join(ac, "eval-results-iter-%d" % k, "code_%d_result.txt" % i))
            parent = parents[p] if p < len(parents) else None
            kind = "translate" if k <= translate_iters else "optimize"
            add({"id": "%d.%d" % (k, i), "iter": k, "parent": parent["id"] if parent else None, "kind": kind,
                 "plan": plan, "title": plan_title(plan),
                 "technique": technique(plan, menu) or ("translate to CUDA" if kind == "translate" else None),
                 "code": read(f), "correct": bool(res.get("correct")), "latency": res.get("latency")})
    kept = {n["id"] for k in iters for n in beam_of(k) if n}
    return nodes, kept, meta, iters


# ---------------------------------------------------------------- report


def fmt_ms(v):
    return "%.2f ms" % v if v is not None else "-"


def ratio(a, b):
    return "%.2fx" % (a / b) if a and b else "-"


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    run = argv[0]
    out_dir = argv[argv.index("--out") + 1] if "--out" in argv else os.path.join(run, "trace")
    ac = run if glob.glob(os.path.join(run, "candidates-iter-*")) else os.path.join(run, "autocomp_output")
    if not os.path.exists(os.path.join(ac, "candidates-iter-0", "candidate_0.txt")):
        sys.exit("no AutoComp search in %s (no candidates-iter-0/candidate_0.txt: did the starting code fail? "
                 "see eval-results-iter-0/ and eval_outputs/)" % run)
    eval_dir = argv[argv.index("--eval") + 1] if "--eval" in argv else os.path.join(run, "eval_outputs")

    nodes, kept, meta, iters = build(ac)
    outs = eval_outputs(eval_dir)
    for n in nodes:
        n["eval_output"] = outs.get(norm(n["code"]))
        n["outcome"] = "start (PyTorch reference)" if n["kind"] == "start" else outcome(n["code"], n["eval_output"], n)
    byid = {n["id"]: n for n in nodes}
    eager, comp = ref_times([o for o in outs.values()])
    ref = eager or byid["0"]["latency"]
    ref_label = "PyTorch eager, timed in this run" if eager else "the starting code's latency in this run"

    real = [n for n in nodes if n["outcome"] == "correct (real CUDA)" and n["latency"]]
    best = min(real, key=lambda n: n["latency"]) if real else None
    path = []
    n = best
    while n:
        path.append(n)
        n = byid.get(n["parent"]) if n["parent"] else None
    path.reverse()

    prob = meta.get("problem", "?")
    rm = os.path.join(ac, "run_metrics.json")
    total_min = json.loads(read(rm)).get("run_total_s", 0) / 60 if os.path.exists(rm) else None
    gen = [n for n in nodes if n["kind"] != "start"]
    L = ["# Optimization trace: %s" % prob, "",
         "Run: `%s`" % os.path.abspath(run), "",
         "| | |", "|---|---|",
         "| Search | %d rounds finished (%d translate + %d optimize), beam %s, %s plans per kernel |" % (
             max(iters), min(max(iters), int(meta.get("translate_iters", 0))),
             max(iters) - min(max(iters), int(meta.get("translate_iters", 0))),
             meta.get("beam_size", "?"), meta.get("num_plan_candidates", "?")),
         "| Kernels generated | %d (%d correct real CUDA, %d correct but PyTorch only) |" % (
             len(gen), len(real), sum(n["outcome"].startswith("correct, but") for n in gen)),
         "| Reference | eager %s, torch.compile %s (median over this run's evals) |" % (fmt_ms(eager), fmt_ms(comp)),
         "| Best real-CUDA kernel | %s |" % ("%s: %s, **%s eager**, %s torch.compile" % (
             best["id"], fmt_ms(best["latency"]), ratio(ref, best["latency"]), ratio(comp, best["latency"]))
             if best else "none"),
         "| Wall-clock | %s |" % ("%.0f min" % total_min if total_min else "-"), ""]
    if not outs:
        L += ["> No eval outputs found (`%s`): outcomes come from AutoComp's results only, and a kernel that never "
              "compiles its CUDA cannot be told apart from a real one." % eval_dir, ""]

    if best:
        L += ["## Best kernel's path", "",
              "Each step applies one plan to its parent. *Technique* is what the agent's plan says it applies "
              "(not verified). Speedups are latency ratios vs %s." % ref_label, "",
              "| Step | Kernel | Round | Technique (agent's claim) | Plan says | Latency | vs parent | vs reference |",
              "|---|---|---|---|---|---|---|---|"]
        for s, n in enumerate(path):
            par = byid.get(n["parent"]) if n["parent"] else None
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                s, n["id"], n["kind"], esc(n["technique"] or "(unlabeled)") if s else "-", esc(n["title"]),
                fmt_ms(n["latency"]), ratio(par["latency"], n["latency"]) if par else "-", ratio(ref, n["latency"])))
        L.append("")

    L += ["## Every kernel", "", "`kept` = selected for the beam (a parent for the next round).", "",
          "| Kernel | Parent | Round | Technique (agent's claim) | Outcome | Latency | vs parent | kept |",
          "|---|---|---|---|---|---|---|---|"]
    for n in nodes:
        par = byid.get(n["parent"]) if n["parent"] else None
        ok = n["outcome"].startswith("correct")
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            n["id"], n["parent"] or "-", n["kind"], esc(n["technique"] or "(unlabeled)") if n["kind"] != "start" else "-",
            n["outcome"], fmt_ms(n["latency"]) if ok or n["kind"] == "start" else "-",
            ratio(par["latency"], n["latency"]) if ok and par and par["latency"] else "-", "yes" if n["id"] in kept else ""))
    L.append("")

    stats = {}
    for n in gen:
        t = n["technique"] or "(unlabeled)"
        s = stats.setdefault(t, {"tried": 0, "correct": 0, "faster": 0, "best": None})
        s["tried"] += 1
        par = byid.get(n["parent"]) if n["parent"] else None
        if n["outcome"] == "correct (real CUDA)":
            s["correct"] += 1
            if par and par["latency"] and n["latency"]:
                g = par["latency"] / n["latency"]
                s["faster"] += g > 1.02
                s["best"] = g if s["best"] is None else max(s["best"], g)
    L += ["## Techniques tried", "", "Per menu item the agent claimed. *Faster* = correct real-CUDA kernel >2% faster "
          "than its parent.", "", "| Technique (agent's claim) | Tried | Correct | Faster than parent | Best gain over parent |",
          "|---|---|---|---|---|"]
    for t, s in sorted(stats.items(), key=lambda kv: (-kv[1]["faster"], -kv[1]["tried"])):
        L.append("| %s | %d | %d | %d | %s |" % (esc(t), s["tried"], s["correct"], s["faster"],
                                                 "%.2fx" % s["best"] if s["best"] else "-"))
    L.append("")

    L += mermaid(nodes, [n["id"] for n in path], kept)

    os.makedirs(out_dir, exist_ok=True)
    if best:
        L += ["## Step details", ""]
        for s, n in enumerate(path[1:], 1):
            par = byid[n["parent"]]
            diff = list(difflib.unified_diff(par["code"].splitlines(), n["code"].splitlines(),
                                             "%s (parent)" % par["id"], n["id"], lineterm=""))
            with open(os.path.join(out_dir, "step_%d.diff" % s), "w", encoding="utf-8") as f:
                f.write("\n".join(diff) + "\n")
            add_, del_ = sum(l.startswith("+") and not l.startswith("+++") for l in diff), \
                sum(l.startswith("-") and not l.startswith("---") for l in diff)
            plan = "\n".join(l for l in (n["plan"] or "").split("```")[0].strip().splitlines()[:25])
            L += ["### Step %d: %s -> %s, %s (%s vs parent)" % (s, par["id"], n["id"], esc(n["technique"] or "(unlabeled)"),
                                                            ratio(par["latency"], n["latency"])), "",
                  "Code change: +%d / -%d lines ([step_%d.diff](step_%d.diff)). The agent's plan (before its code):" % (
                      add_, del_, s, s), "", "> " + plan.replace("\n", "\n> "), ""]
    with open(os.path.join(out_dir, "trace.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "trace.json"), "w", encoding="utf-8") as f:
        json.dump({"problem": prob, "reference_eager_ms": eager, "reference_compile_ms": comp,
                   "best": best["id"] if best else None, "path": [n["id"] for n in path],
                   "nodes": [{k: v for k, v in n.items() if k != "eval_output"} for n in nodes]}, f, indent=1)
    if best:
        with open(os.path.join(out_dir, "best_kernel.py"), "w", encoding="utf-8") as f:
            f.write(best["code"])
    print("wrote %s (trace.md, trace.json%s)" % (out_dir, ", best_kernel.py, step_*.diff" if best else ""))
    return 0


def esc(s):
    return (s or "").replace("|", "\\|").replace("\n", " ")


def mermaid(nodes, on_path, kept):
    """Search tree as a Mermaid diagram (GitHub renders it)."""
    L = ["## Search tree", "", "Bold border: best kernel's path. Green: correct real CUDA. Red: failed. "
         "Grey: correct but PyTorch only.", "", "```mermaid", "flowchart LR"]
    for n in nodes:
        tech = (n["technique"] or ("start" if n["kind"] == "start" else "?"))
        tech = re.sub(r"[\"\[\]{}()<>|#;`]", "", tech)[:38]
        lat = ("%.1f ms" % n["latency"]) if n["latency"] and (n["outcome"].startswith("correct") or n["kind"] == "start") else "x"
        L.append('  n%s["%s<br/>%s<br/>%s"]' % (n["id"].replace(".", "_"), n["id"], tech, lat))
        if n["parent"]:
            L.append("  n%s --> n%s" % (n["parent"].replace(".", "_"), n["id"].replace(".", "_")))
    L += ["  classDef ok fill:#d4edda,stroke:#2e7d32", "  classDef bad fill:#f8d7da,stroke:#c62828",
          "  classDef py fill:#e9ecef,stroke:#6c757d", "  classDef path stroke-width:4px"]
    for n in nodes:
        cls = "ok" if n["outcome"] in ("correct (real CUDA)", "start (PyTorch reference)") else (
            "py" if n["outcome"].startswith("correct") else "bad")
        L.append("  class n%s %s" % (n["id"].replace(".", "_"), cls))
    if on_path:
        L.append("  class %s path" % ",".join("n" + i.replace(".", "_") for i in on_path))
    return L + ["```", ""]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
