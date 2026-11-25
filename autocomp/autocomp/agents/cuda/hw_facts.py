# LOCAL PATCH (new file, explainability): run-specific hardware facts for the plan prompt, and the rule asking each
# plan for a checkable prediction (scripts/explain_run.py checks it against measurements). Stdlib only.
#   AUTOCOMP_HW_FACTS=<sol.json>    (written by scripts/sol_bound.py on the run's node)
#   AUTOCOMP_PLAN_PREDICTION=1
import json
import os

PREDICTION_RULE = (
    "End the plan with exactly one line of the form "
    "`Prediction: <the kernel or op that gets faster>: <X> ms -> <Y> ms; total <A> ms -> <B> ms; because "
    "<the bottleneck this removes>`, using the profile and hardware facts above for the numbers.")


def load_sol(path=None):
    path = path or os.environ.get("AUTOCOMP_HW_FACTS")
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def problem_key(prob) -> str:
    """'L2_25' for Prob(kb-level2, 25); '' without a problem."""
    if prob is None:
        return ""
    return f"L{str(prob.prob_type).rsplit('level', 1)[-1]}_{prob.prob_id}"


def sol_multiple(sol, key, latency_ms) -> str:
    entry = (sol or {}).get("problems", {}).get(key)
    if not entry or not latency_ms or entry.get("t_sol_ms", 0) <= 0:
        return ""
    return f"{latency_ms / entry['t_sol_ms']:.1f}x T_SOL"


def facts_text(sol, key, multiples: bool = True) -> str:
    """Hardware block for the plan prompt; '' if the problem has no entry. multiples: the prompt above gave
    latencies as multiples of T_SOL (only then does the block say so)."""
    entry = (sol or {}).get("problems", {}).get(key)
    if not entry:
        return ""
    p = sol["peaks"]
    bound = entry.get("bound", "?")
    return (
        f"Hardware facts (measured on this run's GPU): {p['gpu']}, DRAM bandwidth {p['dram_gbps']:.0f} GB/s, "
        f"dense matmul rates FP32 {p['fp32_tflops']:.0f} / TF32 {p['tf32_tflops']:.0f} / FP16 "
        f"{p['fp16_tflops']:.0f} TFLOP/s.\n"
        f"This problem: {entry['flops'] / 1e9:.1f} GFLOP of matmul/convolution work and {entry['bytes'] / 1e6:.0f} MB "
        f"that must cross DRAM at least once, so no kernel can be faster than T_SOL = {entry['t_sol_ms']:.2f} ms "
        f"(speed of light; the problem is {bound}-bound at that limit)."
        + (" Latencies above are also given as multiples of T_SOL: aim at the largest gap." if multiples else "")
        + "\n")
