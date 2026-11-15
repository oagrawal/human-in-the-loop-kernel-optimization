"""Summarize AutoComp pilot runs: outcome of every generated kernel, best speedup, tokens, time.

usage: python3 summarize.py <results_dir>     (e.g. results/translate; one subfolder per problem, L<level>_<id>)
Speedups use experiment 01's fp32 eager and torch.compile baselines. Stdlib only.
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = f"{HERE}/../01_kernelbench_qwen36_oneshot/results/baselines/"
BASE = json.load(open(B + "baseline_time_torch.json"))
COMP = json.load(open(B + "baseline_time_torch_compile_inductor_default.json"))


def outcome(code, out):
    if "Static check failed" in out:
        return "static check: no CUDA kernel" if "Missing __global__" in out else "static check: other (e.g. `pass`)"
    if "runtime_stats={'mean':" in out and "correctness=True" in out:
        # KernelBench's static check only looks for `__global__`; require that the CUDA is compiled.
        if not re.search(r"load_inline\s*\(|cpp_extension\.load\s*\(", code):
            return "correct, but CUDA never compiled (PyTorch only)"
        return "correct (real CUDA)"
    if "Error building extension" in out or "compiled=False" in out:
        return "build / load failed"
    if "correctness=False" in out:
        return "wrong output or runtime error"
    return "eval crashed or timed out"


def main(root):
    lines = ["| Problem | Kernels | " + " | ".join(OUTCOMES) + " | Best real kernel | Max prompt tok | Max output tok | Calls at 60K cap | Time (min) |",
             "|" + "---|" * (len(OUTCOMES) + 7)]
    for d in sorted(glob.glob(f"{root}/L*_*")):
        level, pid = os.path.basename(d)[1:].split("_")
        seed_src = open(glob.glob(f"{HERE}/../../KernelBench/KernelBench/level{level}/{pid}_*.py")[0]).read().replace("Model", "ModelNew")
        counts, best = {o: 0 for o in OUTCOMES}, None
        for code_f in glob.glob(f"{d}/eval_outputs/*_code.py"):
            code, out = open(code_f).read(), open(code_f.replace("_code.py", "_output.txt")).read()
            if code == seed_src:
                continue  # the PyTorch reference AutoComp starts from
            o = outcome(code, out)
            counts[o] += 1
            if o == "correct (real CUDA)":
                t = float(re.search(r"Custom Kernel exec time: ([0-9.]+) ms", out).group(1))
                best = t if best is None else min(best, t)
        base, comp = (next(v["mean"] for k, v in b[f"level{level}"].items() if k.split("_")[0] == pid) for b in (BASE, COMP))
        gens = [json.loads(l) for l in open(f"{d}/generations.jsonl")]
        ok = [g for g in gens if "error" not in g]
        minutes = json.load(open(f"{d}/autocomp_output/run_metrics.json"))["run_total_s"] / 60
        lines.append(f"| L{level} #{pid} | {sum(counts.values())} | " + " | ".join(str(counts[o]) for o in OUTCOMES)
                     + (f" | {best} ms: {base / best:.2f}x eager ({base}), {comp / best:.2f}x compile ({comp})" if best else " | none")
                     + f" | {max(g['prompt_tokens'] for g in ok)} | {max(g['completion_tokens'] for g in ok)}"
                     + f" | {sum(g['finish_reason'] == 'length' for g in ok)} | {minutes:.0f} |")
    print("\n".join(lines))


OUTCOMES = ["static check: no CUDA kernel", "static check: other (e.g. `pass`)", "build / load failed",
            "wrong output or runtime error", "eval crashed or timed out",
            "correct, but CUDA never compiled (PyTorch only)", "correct (real CUDA)"]

if __name__ == "__main__":
    main(sys.argv[1])
