#!/usr/bin/env python3
"""Local CPU unit tests for experiment 13 (causal variant generation + analyze.py)."""
import ast
import importlib.util
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


causal = _load("causal_ablate", os.path.join(HERE, "causal_ablate.py"))
analyze = _load("analyze13", os.path.join(HERE, "analyze.py"))


def test_make_variants():
    src = open(causal.BEST_KERNEL, encoding="utf-8").read()
    variants = causal.make_variants(src)
    assert len(variants) == 6
    names = [v[0] for v in variants]
    assert names == ["full", "minus_early_exit", "minus_float4", "minus_channels_last", "minus_cudnn_bench", "minus_fused_cuda"]
    seen_codes = set()
    for name, _, code in variants:
        ast.parse(code)
        assert f'"ablate_{name}"' in code
        assert code not in seen_codes
        seen_codes.add(code)


def test_analyze_with_exp08_ref():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "causal"))
        with open(os.path.join(d, "causal", "causal_ablation.md"), "w") as f:
            f.write("# Part B: Causal Step-Undo\n\n| Variant | Median (ms) |\n|---|---|\n| `full` | 7.83 |")
        md = analyze.build_summary(d, os.path.join(REPO, "experiments/09_luna_more_problems/results/sol.json"))
        assert "all_hw (exp08)" in md
        assert "7.83 ms" in md
        assert "# Part B: Causal Step-Undo" in md


if __name__ == "__main__":
    test_make_variants()
    test_analyze_with_exp08_ref()
    print("test_hardware_ablation.py: OK")
