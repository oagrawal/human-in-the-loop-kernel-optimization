#!/usr/bin/env python3
"""Local CPU unit tests for experiment 11 harness_eval helpers."""
import csv
import importlib.util
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("harness_eval", os.path.join(HERE, "harness_eval.py"))
he = importlib.util.module_from_spec(spec)
spec.loader.exec_module(he)


def test_parse_targets_and_summary():
    targets = he._parse_targets([
        "exp09_luna:1:88:experiments/09_luna_more_problems/results/L1_88/trace/best_kernel.py",
        "exp08_luna:2:25:experiments/08_autocomp_luna_explain/results/L2_25/trace/best_kernel.py",
    ])
    assert len(targets) == 2
    assert targets[0][:3] == ("exp09_luna", 1, 88)
    assert os.path.exists(targets[0][3])
    assert os.path.exists(targets[1][3])

    with tempfile.TemporaryDirectory() as d:
        csv_p = os.path.join(d, "harness_results.csv")
        sol_p = os.path.join(d, "sol.json")
        md_p = os.path.join(d, "summary.md")
        with open(sol_p, "w") as f:
            json.dump({
                "peaks": {"gpu": "NVIDIA A100-PCIE-40GB", "dram_gbps": 1378, "fp32_tflops": 18, "tf32_tflops": 129, "fp16_tflops": 254},
                "problems": {"L1_88": {"t_sol_ms": 0.389}},
            }, f)
        with open(csv_p, "w", newline="") as f:
            cols = [
                "label", "level", "problem", "kernel_path", "t_sol_ms",
                "ref_eager_ms", "ref_eager_tf32_ms", "ref_compile_ms", "ref_compile_tf32_ms", "ref_eager_l2flush_ms",
                "kb_upstream_outcome", "kb_upstream_ms", "kb_antihack_outcome", "kb_antihack_ms", "kb_antihack_hack",
                "iso_kernel_ms", "iso_kernel_nobench_ms", "iso_kernel_l2flush_ms",
            ]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow({
                "label": "exp09_luna", "level": "1", "problem": "88", "kernel_path": "k.py", "t_sol_ms": "0.3890",
                "ref_eager_ms": "3.5300", "ref_eager_tf32_ms": "3.5000", "ref_compile_ms": "0.4600",
                "ref_compile_tf32_ms": "0.4600", "ref_eager_l2flush_ms": "3.6000",
                "kb_upstream_outcome": "correct (real CUDA)", "kb_upstream_ms": "0.400",
                "kb_antihack_outcome": "correct (real CUDA)", "kb_antihack_ms": "0.405", "kb_antihack_hack": "",
                "iso_kernel_ms": "0.4000", "iso_kernel_nobench_ms": "0.4010", "iso_kernel_l2flush_ms": "0.4200",
            })
        he.summarize(md_p, csv_p, sol_path=sol_p)
        text = open(md_p).read()
        assert "8.82x" in text
        assert "97%" in text
        assert "KB-Verified" in text


if __name__ == "__main__":
    test_parse_targets_and_summary()
    print("test_harness_eval.py: OK")
