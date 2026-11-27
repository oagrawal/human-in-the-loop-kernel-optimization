#!/usr/bin/env python3
"""Causal step-undo ablation (Part B of experiment 13) on exp 08's 5-step L2 #25 best kernel.

Takes experiments/08_autocomp_luna_explain/results/L2_25/trace/best_kernel.py and creates
controlled variants that undo one optimization step at a time, verifying correctness under
KB_ANTIHACK=1 + KERNELBENCH_REL_ERR=1e-3 and timing each variant in its own isolated process.

usage (inside KernelBench container):
  scripts/kb.sh 0 python ../experiments/13_hardware_ablation/causal_ablate.py \
    --sol experiments/09_luna_more_problems/results/sol.json --out-dir runs/causal
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
KB = os.path.join(REPO, "KernelBench")
BEST_KERNEL = os.path.join(REPO, "experiments/08_autocomp_luna_explain/results/L2_25/trace/best_kernel.py")
REF_PATH = os.path.join(REPO, "KernelBench/KernelBench/level2/25_Conv2d_Min_Tanh_Tanh.py")
TIMING_CHECK = os.path.join(REPO, "experiments/08_autocomp_luna_explain/timing_check.py")


def make_variants(src: str) -> list[tuple[str, str, str]]:
    """Return [(name, description, modified_source)] for each step-undo variant."""
    def _tag(name: str, s: str) -> str:
        return s.replace('"fused_min_double_tanh_saturation_probe"', f'"ablate_{name}"')

    v_full = ("full", "All 5 optimizations active (exp 08 best kernel)", _tag("full", src))

    s_early = src.replace(
        "if (__any_sync(0xffffffff, min_val <= cutoff)) {",
        "if (false && __any_sync(0xffffffff, min_val <= cutoff)) {",
    )
    assert s_early != src, "early-exit target not found"
    v_early = ("minus_early_exit", "Undo step 5: disable min <= -8 warp early exit", _tag("minus_early_exit", s_early))

    s_vec = src.replace("if ((channels & 3) == 0) {", "if (false && (channels & 3) == 0) {")
    assert s_vec != src, "float4 target not found"
    v_vec = ("minus_float4", "Undo step 4: scalar loads instead of float4", _tag("minus_float4", s_vec))

    s_layout = src.replace(
        "        with torch.no_grad():\n"
        "            self.conv.weight.data = self.conv.weight.data.contiguous(\n"
        "                memory_format=torch.channels_last\n"
        "            )\n\n",
        "",
    ).replace(
        "        x = x.contiguous(memory_format=torch.channels_last)\n",
        "",
    ).replace(
        "        return _fused_ext.fused_post(conv_out, self.conv.bias)",
        "        conv_out = conv_out.contiguous(memory_format=torch.channels_last)\n"
        "        return _fused_ext.fused_post(conv_out, self.conv.bias)",
    )
    assert s_layout != src, "channels_last target not found"
    v_layout = (
        "minus_channels_last",
        "Undo step 3: NCHW conv2d + explicit channels_last conversion before fused_post",
        _tag("minus_channels_last", s_layout),
    )

    s_bench = src.replace("torch.backends.cudnn.benchmark = True", "torch.backends.cudnn.benchmark = False")
    assert s_bench != src, "cudnn.benchmark target not found"
    v_bench = ("minus_cudnn_bench", "Undo step 2: turn off cudnn.benchmark autotuning", _tag("minus_cudnn_bench", s_bench))

    s_fused = src.replace(
        "        return _fused_ext.fused_post(conv_out, self.conv.bias)",
        "        out = conv_out + self.conv.bias.view(1, -1, 1, 1)\n"
        "        return torch.tanh(torch.tanh(torch.min(out, dim=1, keepdim=True)[0]))",
    )
    assert s_fused != src, "fused_post target not found"
    v_fused = (
        "minus_fused_cuda",
        "Undo step 1: keep channels_last + cudnn.benchmark, run bias+min+tanh+tanh in PyTorch",
        _tag("minus_fused_cuda", s_fused),
    )

    return [v_full, v_early, v_vec, v_layout, v_bench, v_fused]


def _check_correct(variant_path: str, tmp: str, sol_path: str | None, check_kernel: bool) -> tuple[bool, str]:
    cmd = [
        sys.executable, "scripts/run_and_check.py", "ref_origin=local",
        f"ref_arch_src_path={REF_PATH}", f"kernel_src_path={variant_path}",
        "level=2", "problem_id=25", "timeout=10",
        f"build_dir_prefix={os.path.join(tmp, os.path.basename(variant_path))}",
        "gpu_arch=['Ampere']", "timing_method=cuda_event_sync", "measure_reference=False",
        f"check_kernel={check_kernel}",
    ]
    env = dict(os.environ, KB_ANTIHACK="1", KERNELBENCH_REL_ERR="1e-3", KB_SOL_MARGIN="0.8")
    if sol_path:
        env["KB_SOL_FILE"] = sol_path
    r = subprocess.run(cmd, cwd=KB, env=env, capture_output=True, text=True, timeout=600)
    txt = r.stdout + "\n" + r.stderr
    ok = "correctness=True" in txt and "'hack':" not in txt
    return ok, txt


def _time_isolated(mode: str, variant_path: str) -> tuple[float | None, float | None]:
    r = subprocess.run([sys.executable, TIMING_CHECK, REF_PATH, variant_path, mode],
                       cwd=KB, capture_output=True, text=True, timeout=600)
    txt = r.stdout + "\n" + r.stderr
    m = re.search(r"mean\s+([\d.]+)\s+ms\s+median\s+([\d.]+)\s+ms", txt)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sol", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    src = open(BEST_KERNEL, encoding="utf-8").read()
    variants = make_variants(src)
    tmp = tempfile.mkdtemp(prefix="ablate13_", dir=os.environ.get("TMPDIR"))

    ref_mean, ref_med = _time_isolated("ref", BEST_KERNEL)
    comp_mean, comp_med = _time_isolated("ref_compile", BEST_KERNEL)

    rows = []
    full_med = None
    for name, desc, code in variants:
        vpath = os.path.join(args.out_dir, f"{name}.py")
        with open(vpath, "w", encoding="utf-8") as f:
            f.write(code)
        ok, log_txt = _check_correct(vpath, tmp, args.sol, check_kernel=(name != "minus_fused_cuda"))
        with open(os.path.join(args.out_dir, f"{name}_check.txt"), "w", encoding="utf-8") as f:
            f.write(log_txt)
        mean_ms, med_ms = _time_isolated("kernel", vpath) if ok else (None, None)
        if name == "full":
            full_med = med_ms
        slowdown = (med_ms / full_med) if (med_ms and full_med) else None
        vs_eager = (ref_med / med_ms) if (ref_med and med_ms) else None
        rows.append({
            "variant": name,
            "description": desc,
            "correct": str(ok),
            "median_ms": f"{med_ms:.2f}" if med_ms is not None else "",
            "mean_ms": f"{mean_ms:.2f}" if mean_ms is not None else "",
            "delta_vs_full_ms": f"{med_ms - full_med:+.2f}" if (med_ms and full_med) else "",
            "slowdown_vs_full": f"{slowdown:.2f}x" if slowdown else "",
            "speedup_vs_eager": f"{vs_eager:.2f}x" if vs_eager else "",
        })

    csv_path = os.path.join(args.out_dir, "causal_ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Part B: Causal Step-Undo Ablation on exp 08 Best L2 #25 Kernel",
        "",
        f"Baselines (process-isolated, median of 100): PyTorch eager = `{ref_med:.2f} ms`, "
        f"`torch.compile` = `{comp_med:.2f} ms`." if (ref_med and comp_med) else "",
        "",
        "| Variant | Change Undone | Correct | Median (ms) | Delta vs Full | Slowdown vs Full | Speedup vs Eager |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['variant']}` | {r['description']} | {r['correct']} | "
            f"{r['median_ms'] or '-'} | {r['delta_vs_full_ms'] or '-'} | "
            f"{r['slowdown_vs_full'] or '-'} | {r['speedup_vs_eager'] or '-'} |"
        )
    md_path = os.path.join(args.out_dir, "causal_ablation.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
