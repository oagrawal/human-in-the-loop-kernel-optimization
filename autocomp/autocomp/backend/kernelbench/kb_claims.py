# LOCAL PATCH (new file, experiment 10): claims about one optimization step, and the deterministic checker.
#
# A plan's prediction and an explainer's note are both written as a JSON object of claims at three levels:
#   source   (what changed in the code)   checked against the profile's kernel list and the code (parent vs child)
#   hardware (why it is faster / slower)  checked against Nsight Compute counters (parent vs child)
#   amount   (by how much)                checked against measured times
# Every claim gets "verified", "refuted" or "unverifiable" (malformed, or the data to test it is missing).
# Used inside the search (AUTOCOMP_CLAIMS=1, search.py) and by experiments/10_verified_notes/analyze.py.
# Stdlib only (scripts/tests/test_kb_claims.py loads it without torch).
#
# A measurement ("meas") of one kernel is a dict:
#   {"total_ms": eval latency, "kernels": {gpu kernel name: ms per call} (torch.profiler),
#    "ncu": [{"name", "ms", "dram_pct", "sm_pct", "occupancy_pct", "l1_hit_pct", "l2_hit_pct", "tensor_pct", "regs",
#             "dram_bytes", "bank_conflicts", "instructions"}] (kb_ncu.parse_csv), "code": source}
import difflib
import json
import re

# ---------------------------------------------------------------- vocabulary

# source: change -> (what it means, how it is checked)
SOURCE = {
    "fused": "the named kernels were merged into fewer kernels (named kernels gone, fewer kernels in total)",
    "removed_kernel": "the named kernel no longer runs (e.g. a layout conversion or a library kernel was removed)",
    "custom_kernel_added": "more custom CUDA kernels (__global__) in the code",
    "layout_change": "a different tensor memory layout (channels_last / memory_format / NHWC) in the code",
    "tensor_core_code": "Tensor Core code or settings added (mma / wmma / TF32)",
    "shared_memory": "more shared memory (__shared__) use in the code",
    "vectorized_access": "wider loads / stores (float2 / float4 / int4) in the code",
    "async_copy": "asynchronous copies (cp.async / memcpy_async / __pipeline) in the code",
    "loop_unrolling": "more unrolled loops (#pragma unroll) in the code",
    "autotune": "library autotuning turned on (cudnn.benchmark) in the code",
}
# hardware: mechanism -> (ncu field, direction, what it means)
HARDWARE = {
    "tensor_cores_up": ("tensor_pct", +1, "more Tensor Core use"),
    "dram_bytes_down": ("dram_bytes", -1, "fewer bytes moved to / from main memory (DRAM)"),
    "occupancy_up": ("occupancy_pct", +1, "more warps active per SM (more parallelism)"),
    "sm_busy_up": ("sm_pct", +1, "the SMs (processors) are busier"),
    "l1_hit_up": ("l1_hit_pct", +1, "more L1 cache hits (better reuse)"),
    "l2_hit_up": ("l2_hit_pct", +1, "more L2 cache hits (better reuse)"),
    "bank_conflicts_down": ("bank_conflicts", -1, "fewer shared-memory bank conflicts"),
    "instructions_down": ("instructions", -1, "fewer instructions executed (less work)"),
    "registers_down": ("regs", -1, "fewer registers per thread"),
    "fewer_launches": (None, -1, "fewer GPU kernels launched per call"),
}
PCT_FIELDS = {"tensor_pct", "occupancy_pct", "sm_pct", "l1_hit_pct", "l2_hit_pct"}
PCT_MIN = 3.0       # percentage fields: a change must be at least 3 points
REL_MIN = 0.10      # other counters: at least 10%
AMOUNT_TOL = 0.25   # a predicted time is right if the measured time is within 25% of it
_STOP = {"kernel", "kernels", "the", "op", "ops", "and", "of", "custom", "cuda", "void", "float", "const", "int",
         "unnamed", "native", "at", "launch", "time"}

TEMPLATE = (
    '{"source": [{"change": "<one of: ' + " | ".join(SOURCE) + '>", "kernels": ["<kernel name>", ...], '
    '"detail": "<free text>"}],\n'
    ' "hardware": [{"mechanism": "<one of: ' + " | ".join(HARDWARE) + '>", '
    '"kernel": "<kernel name, or empty for the whole program>", "detail": "<free text>"}],\n'
    ' "amount": {"kernel": "<kernel name>", "kernel_ms": [<before>, <after>], "total_ms": [<before>, <after>]},\n'
    ' "summary": "<one plain-English sentence for a human reader>"}\n'
    '"change" and "mechanism" must be exactly one of the listed words; put any description in "detail".')


def vocabulary_text() -> str:
    return ("Allowed source changes: " + "; ".join(f"{k} ({v})" for k, v in SOURCE.items()) + ".\n"
            "Allowed hardware mechanisms: " + "; ".join(f"{k} ({v[2]})" for k, v in HARDWARE.items()) + ".\n"
            "Kernel names: as they appear in the profile (a distinctive part of the name is enough).")


PREDICTION_RULE = (
    "End the plan with a JSON block (```json ... ```) predicting the effect of this change, in this format:\n"
    + TEMPLATE + "\n" + vocabulary_text() + "\nUse the profile above for the before times. Claim only what you expect.")

# ---------------------------------------------------------------- parsing


def parse(text):
    """The last JSON object in text with any of source / hardware / amount; None if there is none."""
    if not text:
        return None
    for block in reversed(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) or []):
        obj = _load(block)
        if obj is not None:
            return obj
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for s in reversed(starts):  # a bare object: try from each '{' to the last '}'
        obj = _load(text[s:text.rfind("}") + 1])
        if obj is not None:
            return obj
    return None


def _load(s):
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) and any(k in obj for k in ("source", "hardware", "amount")) else None


def claims_of(obj) -> list:
    """Flat list of claims: {"level", "key", "kernels" / "kernel", "values"}; malformed entries become key None."""
    out = []
    if not obj:
        return out
    for c in obj.get("source") or []:
        c = c if isinstance(c, dict) else {}
        out.append({"level": "source", "key": c.get("change"), "kernels": [k for k in c.get("kernels") or [] if k],
                    "detail": c.get("detail")})
    for c in obj.get("hardware") or []:
        c = c if isinstance(c, dict) else {}
        out.append({"level": "hardware", "key": c.get("mechanism"), "kernel": c.get("kernel") or "",
                    "detail": c.get("detail")})
    a = obj.get("amount") or {}
    if isinstance(a, dict):
        if a.get("total_ms") is not None:
            out.append({"level": "amount", "key": "total_ms", "values": a.get("total_ms")})
        if a.get("kernel_ms") is not None:
            out.append({"level": "amount", "key": "kernel_ms", "kernel": a.get("kernel") or "", "values": a.get("kernel_ms")})
    return out

# ---------------------------------------------------------------- matching measurements


def _words(name):
    return [w for w in re.findall(r"[a-z0-9]+", (name or "").lower()) if len(w) >= 3 and w not in _STOP]


def _matches(claim_name, kernel_name):
    """At least half of the claim name's distinctive words appear in the kernel name."""
    words = _words(claim_name)
    return bool(words) and 2 * sum(w in kernel_name.lower() for w in words) >= len(words)


def _kernel_ms(meas, name):
    """Summed ms of the profile's kernels matching name; None if none match."""
    hit = [ms for k, ms in (meas.get("kernels") or {}).items() if _matches(name, k)]
    return sum(hit) if hit else None


def _ncu_rows(meas, name=""):
    rows = meas.get("ncu") or []
    return [r for r in rows if _matches(name, r["name"])] if name else rows


def _counter(rows, field):
    """A counter over rows: summed for bytes / counts, time-weighted mean for percentages, max for registers."""
    vals = [(r.get(field), r.get("ms") or 0.0) for r in rows if r.get(field) is not None]
    if not vals:
        return None
    if field in PCT_FIELDS:
        w = sum(ms for _, ms in vals)
        return sum(v * ms for v, ms in vals) / w if w > 0 else sum(v for v, _ in vals) / len(vals)
    return max(v for v, _ in vals) if field == "regs" else sum(v for v, _ in vals)


def _moved(before, after, field, direction):
    if before is None or after is None:
        return None
    delta = (after - before) * direction
    if field in PCT_FIELDS:
        return delta >= PCT_MIN
    return delta >= REL_MIN * max(abs(before), 1e-12)


def _count(code, pattern):
    return len(re.findall(pattern, code or ""))


CODE_PATTERNS = {
    "custom_kernel_added": r"__global__",
    "layout_change": r"channels_last|memory_format|NHWC|nhwc",
    "tensor_core_code": r"\bmma\b|mma\.sync|wmma|tf32|TF32",
    "shared_memory": r"__shared__",
    "vectorized_access": r"\b(float2|float4|int4|half2)\b",
    "async_copy": r"cp\.async|memcpy_async|__pipeline",
    "loop_unrolling": r"#pragma\s+unroll",
    "autotune": r"cudnn\.benchmark\s*=\s*True",
}

# ---------------------------------------------------------------- the checker


def check(claim, parent, child):
    """(verdict, evidence) for one claim, given the parent's and child's measurements."""
    level, key = claim["level"], claim.get("key")
    if level == "source":
        if key not in SOURCE:
            return "unverifiable", f"unknown change {key!r}"
        if key in ("fused", "removed_kernel"):
            names = claim.get("kernels") or []
            if not names:
                return "unverifiable", "no kernel named"
            # each name stands for the parent kernels it matches; those exact kernels must be gone from the child
            # (a new fused kernel whose name shares a word, e.g. "min", must not count as the old one still running)
            pk, ck = parent.get("kernels") or {}, child.get("kernels") or {}
            matched = {n: [k for k in pk if _matches(n, k)] for n in names}
            before = [n for n in names if matched[n]]
            if not before:
                return "unverifiable", f"no parent kernel matches {names}"
            gone = [n for n in before if all(k not in ck for k in matched[n])]
            fewer = len(child.get("kernels") or {}) < len(parent.get("kernels") or {})
            ok = len(gone) == len(before) and (fewer or key == "removed_kernel")
            n_p, n_c = len(parent.get("kernels") or {}), len(child.get("kernels") or {})
            return ("verified" if ok else "refuted"), f"{len(gone)}/{len(before)} named kernels gone; kernels {n_p} -> {n_c}"
        b, a = _count(parent.get("code"), CODE_PATTERNS[key]), _count(child.get("code"), CODE_PATTERNS[key])
        if key in ("layout_change", "autotune", "tensor_core_code"):
            ok = a > b or (key == "layout_change" and a != b)
        else:
            ok = a > b
        return ("verified" if ok else "refuted"), f"occurrences in code {b} -> {a}"
    if level == "hardware":
        if key not in HARDWARE:
            return "unverifiable", f"unknown mechanism {key!r}"
        field, direction, _ = HARDWARE[key]
        if field is None:  # fewer_launches
            b, a = len(parent.get("kernels") or {}), len(child.get("kernels") or {})
            if not b or not a:
                return "unverifiable", "no profile"
            return ("verified" if a < b else "refuted"), f"kernels per call {b} -> {a}"
        name = claim.get("kernel") or ""
        pr, cr = _ncu_rows(parent, name), _ncu_rows(child, name)
        scope = name or "whole program"
        if not pr or not cr:  # the named kernel is new or gone: compare the whole program
            pr, cr, scope = _ncu_rows(parent), _ncu_rows(child), "whole program"
        b, a = _counter(pr, field), _counter(cr, field)
        moved = _moved(b, a, field, direction)
        if moved is None:
            return "unverifiable", f"no {field} counter"
        return ("verified" if moved else "refuted"), f"{field} ({scope}) {_fmt(b)} -> {_fmt(a)}"
    if level == "amount":
        v = claim.get("values")
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)):
            return "unverifiable", f"not [before, after] numbers: {v!r}"
        if key == "total_ms":
            m = child.get("total_ms")
        else:
            m = _kernel_ms(child, claim.get("kernel") or "")
            if m is None and _kernel_ms(parent, claim.get("kernel") or "") is not None:
                m = 0.0  # the kernel is gone
        if m is None:
            return "unverifiable", "no measured time for it"
        ok = abs(m - v[1]) <= AMOUNT_TOL * max(v[1], 0.05)
        return ("verified" if ok else "refuted"), f"predicted {v[1]:.3g} ms, measured {m:.3g} ms"
    return "unverifiable", f"unknown level {level!r}"


def _fmt(x):
    return "?" if x is None else (f"{x:.3g}" if abs(x) < 1e4 else f"{x:.3e}")


def check_all(obj, parent, child) -> list:
    """Every claim with its verdict and evidence."""
    out = []
    for c in claims_of(obj):
        v, ev = check(c, parent, child)
        out.append(c | {"verdict": v, "evidence": ev})
    return out


def coverage(checked, parent, child):
    """Share of the step's measured GPU-time reduction in kernels named by verified claims (None if not faster)."""
    pk, ck = parent.get("kernels") or {}, child.get("kernels") or {}
    saved = sum(pk.values()) - sum(ck.values())
    if saved <= 0:
        return None
    names = [n for c in checked if c["verdict"] == "verified" for n in (c.get("kernels") or [c.get("kernel") or ""]) if n]
    hit = {k for k in pk if any(_matches(n, k) for n in names)}
    explained = sum(pk[k] - ck.get(k, 0.0) for k in hit)
    return max(0.0, min(1.0, explained / saved))


def tally(checked) -> dict:
    t = {"verified": 0, "refuted": 0, "unverifiable": 0}
    for c in checked:
        t[c["verdict"]] += 1
    return t

# ---------------------------------------------------------------- explainer prompt and notes


def diff_text(parent_code, child_code, max_lines=400):
    d = list(difflib.unified_diff((parent_code or "").splitlines(), (child_code or "").splitlines(),
                                  "parent.py", "child.py", lineterm="", n=2))
    return "\n".join(d[:max_lines]) + ("\n... (diff truncated)" if len(d) > max_lines else "")


def measurements_text(parent, child):
    def ncu_line(r):
        return (f"  {r['name'][:80]}: {_fmt(r.get('ms'))} ms, tensor {_fmt(r.get('tensor_pct'))}%, DRAM "
                f"{_fmt(r.get('dram_bytes'))} B, occupancy {_fmt(r.get('occupancy_pct'))}%, SM {_fmt(r.get('sm_pct'))}%, "
                f"L1 hit {_fmt(r.get('l1_hit_pct'))}%, L2 hit {_fmt(r.get('l2_hit_pct'))}%, bank conflicts "
                f"{_fmt(r.get('bank_conflicts'))}, instructions {_fmt(r.get('instructions'))}, {r.get('regs')} regs")
    L = [f"Total latency: {_fmt(parent.get('total_ms'))} ms -> {_fmt(child.get('total_ms'))} ms."]
    for tag, m in (("Before", parent), ("After", child)):
        ks = sorted((m.get("kernels") or {}).items(), key=lambda kv: -kv[1])
        L.append(f"{tag}, GPU kernels per call (torch.profiler): " + "; ".join(f"{k[:80]} {ms:.3g} ms" for k, ms in ks[:8]))
        L.append(f"{tag}, Nsight Compute counters per kernel:")
        L += [ncu_line(r) for r in (m.get("ncu") or [])[:6]]
    return "\n".join(L)


def explainer_prompt(mode, parent, child):
    """mode 'diff': the code change only; 'grounded': plus the measured before / after profile and counters."""
    p = ["You are explaining one step of an automated GPU kernel optimization to a human reader.",
         "The step changed the parent program into the child program. Both compute the same result.",
         "Code change (unified diff, parent -> child):", "```diff", diff_text(parent.get("code"), child.get("code")), "```"]
    if mode == "grounded":
        p += ["Measurements of the parent (before) and the child (after), on the same GPU:", measurements_text(parent, child)]
    p += ["Explain what changed (source), why it made the program faster or slower (hardware), and by how much (amount).",
          "Answer with only a JSON object in this format:", TEMPLATE, vocabulary_text(),
          "Claim only what you can support; each claim will be checked against measurements."]
    return "\n".join(p)


_MARK = {"verified": "✓", "refuted": "✗", "unverifiable": "?"}


def _claim_text(c):
    k = c.get("key")
    if c["level"] == "source":
        return f"{k} {c.get('kernels') or ''}".strip()
    if c["level"] == "hardware":
        return f"{k}" + (f" in {c['kernel']}" if c.get("kernel") else "")
    return f"{k} {c.get('kernel') or ''} {c.get('values')}".replace("  ", " ")


def note_text(step, parent_ms, child_ms, outcome, prediction, explanation=None, summary=None):
    """One line per step for the planner: what it predicted / what the explainer said, each claim checked."""
    head = f"Step {step}: {_fmt(parent_ms)} -> {_fmt(child_ms)} ms" if outcome == "correct" else f"Step {step}: {outcome}"
    parts = [head]
    for tag, checked in (("predicted", prediction), ("explained", explanation)):
        if checked:
            parts.append(f"{tag}: " + "; ".join(f"{_MARK[c['verdict']]} {_claim_text(c)} ({c['evidence']})" for c in checked))
    if summary:
        parts.append(f"summary: {summary}")
    return " | ".join(parts)


NOTES_HEADER = ("Notes from earlier steps on this kernel and its ancestors. Each claim was checked against "
                "measurements: ✓ verified, ✗ refuted, ? unverifiable.")

# ---------------------------------------------------------------- the search record (experiment 11)
# One entry per step tried anywhere in the search (all branches, failures included), shown in later plan prompts.
# The arms differ only in what a correct step's entry adds; every arm shows what was tried, what the plan predicted,
# and the latency:
#   control      nothing more
#   raw          the whole program's Nsight Compute counters, parent -> child, uninterpreted
#   explainable  the same counters as a checked explanation: each predicted claim with its verdict and evidence,
#                and the counters that moved past the checker's thresholds
#   attributed   (experiment 12) a checked explanation built around time: where the GPU time changed (per kernel),
#                what limits the slowest kernel now (DRAM / SM throughput as % of peak), and each predicted claim with
#                its verdict, evidence and the time of the kernel it names. No "moved" list: in experiment 11 it made
#                the counter that changed most (bank conflicts, ~2% of the time) look like the problem.
#   path_unchecked / path_checked / tree_checked (experiment 15): control's entries, plus a model-written explanation
#                of what the step did (AUTOCOMP_EXPLAINER=grounded: from its code change and measurements), on the steps
#                of the path to the current kernel (path_*) or on every correct step shown (tree_checked). Unchecked:
#                the explainer's summary and claims as written. Checked: only the claims the checker verified, with
#                their evidence, and the summary only when no claim was refuted. Same entries as control: the
#                explanation is added text, never a replacement.
EXPLAINED_ARMS = ("path_unchecked", "path_checked", "tree_checked")
RECORD_ARMS = ("control", "raw", "explainable", "attributed", *EXPLAINED_ARMS)
RECORD_MAX = 20  # entries per prompt: the steps that led to this kernel, steps tried from it, then the most recent
COUNTERS = [v[0] for v in HARDWARE.values() if v[0]]
FAILED = "failed (build error, wrong output or rejected)"
RECORD_HEADER = {
    "control": "Record of steps tried so far in this search (all branches, failures included). Each entry: step (parent "
               "step) | what the plan said it would change | what it predicted | latency before -> after.",
    "raw": "Record of steps tried so far in this search (all branches, failures included). Each entry: step (parent "
           "step) | what the plan said it would change | what it predicted | latency before -> after | Nsight Compute "
           "counters of the whole program before -> after.",
    "explainable": "Record of steps tried so far in this search (all branches, failures included). Each entry: step "
                   "(parent step) | what the plan said it would change | what it predicted | latency before -> after | "
                   "each predicted claim checked against measurements (✓ verified, ✗ refuted, ? unverifiable) | the "
                   "hardware counters that changed past fixed thresholds (what actually moved).",
    "attributed": "Record of steps tried so far in this search (all branches, failures included). Each entry: step "
                  "(parent step) | what the plan said it would change | what it predicted | latency before -> after | "
                  "where the GPU time changed (per kernel, before -> after) | what limits the slowest kernel now "
                  "(Nsight Compute DRAM / SM throughput, % of peak) | each predicted claim checked against measurements "
                  "(✓ verified, ✗ refuted, ? unverifiable), with the time of the kernel it names.",
}
_EXPLAINED_NOTE = {
    "path_unchecked": " Entries on the path to this kernel also explain what the step did (written from its code change "
                      "and measurements; not checked).",
    "path_checked": " Entries on the path to this kernel also explain what the step did (written from its code change "
                    "and measurements): only claims verified against the measurements, with their evidence.",
    "tree_checked": " Each correct entry also explains what the step did (written from its code change and "
                    "measurements): only claims verified against the measurements, with their evidence.",
}
RECORD_HEADER |= {arm: RECORD_HEADER["control"] + note for arm, note in _EXPLAINED_NOTE.items()}
TIME_MIN = 0.05   # ms: smaller per-kernel time changes are not listed
BOUND_PCT = 60.0  # a kernel at >= 60% of peak DRAM or SM throughput is limited by that resource
SAME_TIME = 0.02  # a kernel within 2% of its old time is "no faster"


def moved(parent, child) -> list:
    """Whole-program counters that changed past the checker's thresholds, e.g. 'tensor_pct up 0.48 -> 25.1'."""
    out = []
    pr, cr = _ncu_rows(parent), _ncu_rows(child)
    for f in COUNTERS:
        b, a = _counter(pr, f), _counter(cr, f)
        for direction, word in ((+1, "up"), (-1, "down")):
            if _moved(b, a, f, direction):
                out.append(f"{f} {word} {_fmt(b)} -> {_fmt(a)}")
    nb, na = len(parent.get("kernels") or {}), len(child.get("kernels") or {})
    if nb and na and nb != na:
        out.append(f"kernels per call {nb} -> {na}")
    return out


def _short(name, n=40):
    name = re.sub(r"^void\s+|\(.*$", "", name or "")
    return name if len(name) <= n else name[:n - 3] + "..."


def time_changes(parent, child, top=3) -> list:
    """The kernels whose GPU time changed most (torch.profiler, ms per call), e.g. 'fused_add_hswish 2.63 -> 2.35 ms'."""
    def by_name(m):  # grouped by short name: a kernel whose signature changed is the same kernel
        out = {}
        for k, ms in (m.get("kernels") or {}).items():
            out[_short(k)] = out.get(_short(k), 0.0) + ms
        return out
    pk, ck = by_name(parent), by_name(child)
    rows = [(k, pk.get(k), ck.get(k)) for k in set(pk) | set(ck)]
    rows = sorted((r for r in rows if abs((r[2] or 0) - (r[1] or 0)) >= TIME_MIN), key=lambda r: -abs((r[2] or 0) - (r[1] or 0)))
    return [f"{k} {'new' if b is None else _fmt(b)} -> {'gone' if a is None else _fmt(a)} ms" for k, b, a in rows[:top]]


def limit(meas):
    """What limits the slowest kernel (by Nsight Compute time): memory, compute, or neither near peak."""
    rows = [r for r in _ncu_rows(meas) if r.get("dram_pct") is not None and r.get("sm_pct") is not None]
    if not rows:
        return None
    k = max(rows, key=lambda r: r.get("ms") or 0)
    d, s = k["dram_pct"], k["sm_pct"]
    kind = ("memory-bound" if d >= s else "compute-bound") if max(d, s) >= BOUND_PCT else "neither memory nor compute near peak"
    return f"{_short(k['name'])} {_fmt(k.get('ms'))} ms, DRAM {d:.0f}% / SM {s:.0f}% of peak: {kind}"


def _time_effect(c, parent, child):
    """For a hardware claim: the named kernel's (or the whole program's) time, and whether it got faster."""
    name = c.get("kernel") or ""
    b, a = (_kernel_ms(parent, name), _kernel_ms(child, name)) if name else (None, None)
    what = "kernel"
    if b is None or a is None:
        b, a, what = parent.get("total_ms"), child.get("total_ms"), "total"
    if b is None or a is None:
        return ""
    verdict = "faster" if a < b * (1 - SAME_TIME) else "slower" if a > b * (1 + SAME_TIME) else "no faster"
    return f"; {what} {_fmt(b)} -> {_fmt(a)} ms: {verdict}"


def record_entry(arm, step, parent_step, parent_ms, child_ms, pred_obj, prediction=None, parent=None, child=None):
    """One record line. child_ms None = the step failed; prediction = check_all() of pred_obj (correct steps)."""
    cl = claims_of(pred_obj)
    tried = [_claim_text(c) for c in cl if c["level"] == "source"]
    predicted = [_claim_text(c) for c in cl if c["level"] != "source"]
    parts = [f"{step} (from {parent_step})", "tried: " + ("; ".join(tried) or "(no source claim)")]
    if predicted:
        parts.append("predicted: " + "; ".join(predicted))
    if child_ms is None:
        return " | ".join(parts + [FAILED])
    parts.append(f"{_fmt(parent_ms)} -> {_fmt(child_ms)} ms")
    if arm == "raw":
        pr, cr = _ncu_rows(parent or {}), _ncu_rows(child or {})
        vals = [f"{f} {_fmt(_counter(pr, f))} -> {_fmt(_counter(cr, f))}" for f in COUNTERS]
        vals.append(f"kernels per call {len((parent or {}).get('kernels') or {})} -> {len((child or {}).get('kernels') or {})}")
        parts.append("counters: " + ", ".join(vals))
    elif arm == "explainable":
        if prediction:
            parts.append("checked: " + "; ".join(f"{_MARK[c['verdict']]} {_claim_text(c)} ({c['evidence']})"
                                                 for c in prediction))
        parts.append("moved: " + (", ".join(moved(parent or {}, child or {})) or "nothing past the thresholds"))
    elif arm == "attributed":
        parent, child = (parent or {}) | {"total_ms": parent_ms}, (child or {}) | {"total_ms": child_ms}
        parts.append("time: " + (", ".join(time_changes(parent, child)) or f"no kernel changed by {TIME_MIN} ms or more"))
        parts.append("limit now: " + (limit(child) or "no counters"))
        if prediction:
            parts.append("checked: " + "; ".join(
                f"{_MARK[c['verdict']]} {_claim_text(c)} ({c['evidence']}"
                f"{_time_effect(c, parent, child) if c['level'] == 'hardware' else ''})" for c in prediction))
    return " | ".join(parts)


def explanation_part(checked: bool, explanation, summary=None) -> str:
    """What a step's entry adds in the explained arms. explanation = check_all() of the explainer's claims."""
    explanation = explanation or []
    if not checked:
        claims = "; ".join(_claim_text(c) for c in explanation)
        parts = [p for p in (summary, claims and f"claims: {claims}") if p]
    else:
        verified = [c for c in explanation if c["verdict"] == "verified"]
        refuted = any(c["verdict"] == "refuted" for c in explanation)
        parts = [summary] if summary and not refuted else []
        parts.append("verified: " + ("; ".join(f"{_claim_text(c)} ({c['evidence']})" for c in verified) or "none"))
    return "explained: " + " | ".join(parts) if parts else ""


def _shown(arm, r, path):
    """An entry's text in this arm: control's, plus its explanation where the arm adds one."""
    if arm in EXPLAINED_ARMS and (arm == "tree_checked" or r["step"] in path):
        extra = r.get("expl_unchecked" if arm == "path_unchecked" else "expl_checked")
        if extra:
            return r["text"] + " | " + extra
    return r["text"]


def record_text(arm, record, path) -> str:
    """The record block for a plan prompt. record: [{"step", "parent", "text"}] in search order; path: step ids from
    the start to the kernel being improved (its last element). Same selection in every arm."""
    if not record:
        return ""
    here = path[-1]
    rank = {}
    for i, r in enumerate(record):
        rank[i] = 0 if r["step"] in path else 1 if r["parent"] == here else 2
    chosen = sorted(sorted(range(len(record)), key=lambda i: (rank[i], -i))[:RECORD_MAX])
    return (f"You are improving kernel {here}, reached by steps {' -> '.join(path)}.\n" + RECORD_HEADER[arm] + "\n"
            + "".join(f"- {_shown(arm, record[i], path)}\n" for i in chosen))

# ---------------------------------------------------------------- the current kernel (experiments 13-14)
# AUTOCOMP_CURRENT=raw|explained adds one block about the kernel being improved to its plan prompt, from its own
# Nsight Compute measurement: raw lists the numbers (per-kernel time, DRAM / SM / Tensor Core % of peak, DRAM bytes,
# total bytes, tensor sizes); explained turns the same numbers into reasons (what limits each kernel, which tensor
# its traffic matches, how much traffic is above the minimum). Every sentence is a threshold rule on a counter.
CURRENT_ARMS = ("raw", "explained")
CURRENT_TOP = 4          # kernels shown, slowest first
TIMES_TOL = 0.15         # "2x the size of X": within 15% of a whole multiple (1-4)
_CONV = re.compile(r"xmma|cudnn|dgrad|implicit_gemm|conv", re.I)


def _label(name):
    """A reader-friendly name: what a library kernel does, else the kernel's own (short) name."""
    short = _short(name)
    if re.search(r"convertTensor", name):
        return "a cuDNN layout conversion (convertTensor)"
    if re.search(r"direct_copy", name):
        return "a PyTorch copy (direct_copy, e.g. a layout change)"
    if _CONV.search(name):
        return f"the cuDNN convolution ({short})"
    if re.search(r"gemm|sgemm", name, re.I):
        return f"a library matrix multiply ({short})"
    if re.search(r"softmax_warp|at::native.*softmax", name):
        return "PyTorch's softmax kernel"
    if re.search(r"\bat::.*elementwise_kernel", name):
        return "a PyTorch elementwise kernel"
    return short


def _gb(x):
    return f"{x / 1e9:.2f} GB"


def _slowest(meas, top):
    return sorted(_ncu_rows(meas), key=lambda r: -(r.get("ms") or 0))[:top]


def _times(x, unit):
    """'2x' if x is within TIMES_TOL of a whole multiple (1-4) of unit, else None."""
    n = round(x / unit) if unit else 0
    return f"{n}x" if 1 <= n <= 4 and abs(x - n * unit) <= TIMES_TOL * n * unit else None


def current_raw(meas, min_bytes, tensors, top=CURRENT_TOP):
    total = sum(r.get("dram_bytes") or 0 for r in _ncu_rows(meas))
    L = ["Nsight Compute counters of this program (one forward call):"]
    L += [f"- {_short(r['name'])}: {r['ms']:.2f} ms, DRAM {r['dram_pct']:.0f}% of peak, SM {r['sm_pct']:.0f}% of peak, "
          f"Tensor Cores {r['tensor_pct']:.0f}% of peak, DRAM traffic {_gb(r['dram_bytes'])}" for r in _slowest(meas, top)]
    L.append(f"- whole program: DRAM traffic {_gb(total)}")
    L.append("Tensor sizes: " + ", ".join(f"{n} is {_gb(b)}" for n, b in tensors) + f"; minimum DRAM traffic {_gb(min_bytes)}.")
    return "\n".join(L)


def current_explained(meas, min_bytes, tensors, t_sol, total_ms, top=CURRENT_TOP):
    total = sum(r.get("dram_bytes") or 0 for r in _ncu_rows(meas))
    L = [f"Why this program takes {total_ms / t_sol:.1f}x the speed-of-light time (checked against Nsight Compute):"]
    for r in _slowest(meas, top):
        d, s, t = r["dram_pct"], r["sm_pct"], r["tensor_pct"]
        if max(d, s) >= BOUND_PCT and d >= s:
            why = f"memory-bound (DRAM at {d:.0f}% of peak), so it can only get faster by moving fewer bytes"
            hits = [(n, name) for name, b in tensors if (n := _times(r["dram_bytes"], b))]
            if hits:
                n, name = min(hits, key=lambda h: int(h[0][:-1]))  # the closest match: fewest multiples
                why += f"; it moves {_gb(r['dram_bytes'])}, {n} the size of {name}"
        elif max(d, s) >= BOUND_PCT:
            why = f"compute-bound (SM at {s:.0f}% of peak), so it can only get faster by doing less or cheaper math"
            why += (f"; Tensor Cores are idle ({t:.0f}%): the math runs on the plain FP32 units" if t < 5 else
                    f"; it already uses Tensor Cores ({t:.0f}% of peak)")
        else:
            why = f"neither memory ({d:.0f}%) nor compute ({s:.0f}%) is near peak"
            if t < 5 and s > d:
                why += f"; Tensor Cores are idle ({t:.0f}%)"
        L.append(f"- {_label(r['name'])} takes {r['ms']:.2f} ms: {why}.")
    L.append(f"- The program moves {_gb(total)} through DRAM; the minimum is {_gb(min_bytes)} (inputs, weights and the "
             f"output, each once). The extra {_gb(total - min_bytes)} is intermediate results written by one kernel "
             f"and read back by another, or data read more than once.")
    return "\n".join(L)


def current_text(arm, meas, sol_entry, tensors, total_ms):
    """The block for AUTOCOMP_CURRENT=arm, or "" without counters or speed-of-light facts."""
    if not meas or not _ncu_rows(meas) or not sol_entry:
        return ""
    if arm == "raw":
        return current_raw(meas, sol_entry["bytes"], tensors)
    return current_explained(meas, sol_entry["bytes"], tensors, sol_entry["t_sol_ms"], total_ms)
