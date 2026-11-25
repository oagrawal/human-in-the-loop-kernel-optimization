# Tests for scripts/explain_run.py (cards per kernel change) and autocomp's hw_facts (plan-prompt hardware facts).
#   python -m pytest scripts/tests/test_explain_run.py -q
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load("explain_run", "scripts/explain_run.py")
hw = _load("hw_facts", "autocomp/autocomp/agents/cuda/hw_facts.py")

SOL = {"peaks": {"gpu": "NVIDIA A100-PCIE-40GB", "dram_gbps": 1400.0, "fp32_tflops": 19.0, "tf32_tflops": 140.0,
                 "fp16_tflops": 250.0, "dense_tflops": 250.0},
       "problems": {"L2_25": {"flops": 1.522e11, "bytes": 5.7e8, "t_sol_ms": 0.61, "bound": "compute"}}}

PRED = "Do X.\n\nPrediction: conv kernel: 13.9 ms -> 4 ms; total 18.5 ms -> 8.6 ms; because the conv is compute-bound"


def test_parse_prediction():
    p = ex.parse_prediction(PRED)
    assert p["target"] == "conv kernel" and p["to_ms"] == 4.0 and p["total_to"] == 8.6
    assert "compute-bound" in p["because"]
    assert ex.parse_prediction("no prediction here") is None


def _prof(**ms):
    return {"total_ms": sum(ms.values()), "kernels": [[k, v, 0] for k, v in ms.items()]}


def test_verdicts():
    p_parent = _prof(conv_kernel=13.9, tanh=0.1)
    pred = ex.parse_prediction(PRED)
    v = ex.verdict(18.5, 8.0, "correct (real CUDA)", pred, p_parent, _prof(conv_kernel=4.1, tanh=0.1))
    assert v[0] == "confirmed"
    assert ex.verdict(18.5, 18.3, "correct (real CUDA)", pred, p_parent, None)[0] == "refuted"  # within 3%
    assert ex.verdict(18.5, 20.0, "correct (real CUDA)", None, None, None)[0] == "refuted"
    assert ex.verdict(18.5, 9.0, "correct (real CUDA)", None, None, None)[0] == "confirmed"  # no named target
    # faster, but the named target did not get faster: the gain came from elsewhere
    v = ex.verdict(18.5, 9.0, "correct (real CUDA)", pred, p_parent, _prof(conv_kernel=13.9, tanh=0.01))
    assert v[0] == "inconclusive"
    assert ex.verdict(18.5, 9.0, "correct (real CUDA)", pred, p_parent, None)[0] == "inconclusive"  # no profile
    assert ex.verdict(18.5, None, "build / load failed", pred, None, None) == ("failed", "build / load failed")


def test_kernel_deltas_top_changes():
    d = ex.kernel_deltas(_prof(a=10.0, b=1.0, c=0.5), _prof(a=4.0, b=1.1, d=2.0))
    assert [x[0] for x in d] == ["a", "d", "c"]
    assert d[0][1:] == (10.0, 4.0)


def _run_dir(tmp_path):
    nodes = [
        {"id": "0", "parent": None, "kind": "start", "plan": None, "title": "", "technique": "", "code": "REF",
         "latency": 18.5, "outcome": "start (PyTorch reference)"},
        {"id": "1.1", "parent": "0", "kind": "optimize", "plan": PRED, "title": "Tensor-core conv",
         "technique": "Use tensor cores", "code": "K11", "latency": 8.0, "outcome": "correct (real CUDA)"},
        {"id": "1.2", "parent": "0", "kind": "optimize", "plan": "Unroll.", "title": "Unroll",
         "technique": "Loop unrolling", "code": "K12", "latency": None, "outcome": "build / load failed"},
    ]
    t = tmp_path / "trace"
    t.mkdir()
    (t / "trace.json").write_text(json.dumps({"problem": "Prob(kb-level2, 25)", "best": "1.1", "path": ["0", "1.1"],
                                              "nodes": nodes}))
    for i, (code, prof) in enumerate([("REF", _prof(conv_kernel=13.9, tanh=0.1)),
                                      ("K11", _prof(conv_kernel=4.1, tanh=0.1))]):
        d = tmp_path / "eval_outputs" / f"profile_x_{i}"
        d.mkdir(parents=True)
        (d / "code_0.py").write_text(code)
        (d / "profile_0.json").write_text(json.dumps(prof))
    return tmp_path


def test_report(tmp_path):
    md = ex.build_report(str(_run_dir(tmp_path)), SOL)
    assert "NVIDIA A100-PCIE-40GB" in md and "T_SOL" in md
    i11, i12 = md.index("### 1.1"), md.index("### 1.2")
    assert i11 < i12  # best path first
    card = md[i11:i12]
    assert "confirmed" in card and "2.31x" in card and "conv_kernel" in card and "13.1x T_SOL" in card
    assert "failed" in md[i12:]


def test_hw_facts_text():
    s = hw.facts_text(SOL, "L2_25")
    assert "NVIDIA A100-PCIE-40GB" in s and "1400 GB/s" in s and "250 TFLOP/s" in s and "compute-bound" in s
    assert "0.61 ms" in s
    assert hw.facts_text(SOL, "L1_1") == ""  # unknown problem: no block
    assert hw.sol_multiple(SOL, "L2_25", 6.1) == "10.0x T_SOL"


def test_prediction_rule_mentions_format():
    assert "Prediction:" in hw.PREDICTION_RULE and "->" in hw.PREDICTION_RULE


def test_problem_key():
    class P:
        prob_type, prob_id = "kb-level2", 25
    assert hw.problem_key(P()) == "L2_25"
    assert hw.problem_key(None) == ""


def test_below_speed_of_light_is_impossible(tmp_path):
    # exp03 L1 #23 kernel 6.0 "ran" at 0.00273 ms against T_SOL 9.38 ms (its timing missed work on other streams)
    run = _run_dir(tmp_path)
    t = json.loads((run / "trace" / "trace.json").read_text())
    t["nodes"][1]["latency"] = 0.0003
    (run / "trace" / "trace.json").write_text(json.dumps(t))
    md = ex.build_report(str(run), SOL)
    head, card = md[:md.index("## Changes")], md[md.index("### 1.1"):md.index("### 1.2")]
    assert "% of speed of light" not in head and "below the speed-of-light floor" in head
    assert "**Verdict: impossible.**" in card and "timing" in card


def test_card_shows_ncu_counters(tmp_path):
    run = _run_dir(tmp_path)
    fixture = (Path(__file__).parent / "fixtures" / "ncu_exp05_L2_25.csv").read_text()
    for d in (run / "eval_outputs").iterdir():
        if (d / "code_0.py").read_text() == "K11":
            (d / "ncu_0.csv").write_text(fixture)
    md = ex.build_report(str(run), SOL)
    card = md[md.index("### 1.1"):md.index("### 1.2")]
    assert "counters" in card and "screen_and_refine" in card and "DRAM 8% of peak" in card and "occupancy 28%" in card


def test_kernel_deltas_ties_in_name_order():
    # equal changes came out in set order, so regenerated reports differed from run to run
    rows = ex.kernel_deltas(_prof(**{f"k{i}": 0.01 for i in range(8)}), _prof(), top=8)
    assert [r[0] for r in rows] == [f"k{i}" for i in range(8)]


def test_prediction_with_cpp_target_and_us():
    p = ex.parse_prediction("Prediction: <unnamed>::screen_and_refine<0>: 2.6 ms -> 1.5 ms; total 2.8 ms -> 1.7 ms; "
                            "because fewer passes")
    assert p["target"] == "<unnamed>::screen_and_refine<0>" and p["from_ms"] == 2.6 and p["total_to"] == 1.7
    q = ex.parse_prediction("Prediction: pack kernel: 120 us -> 40 us; because coalesced")
    assert abs(q["from_ms"] - 0.12) < 1e-9 and abs(q["to_ms"] - 0.04) < 1e-9


def test_unparsed_prediction_is_not_confirmed():
    p = ex.parse_prediction("Plan.\nPrediction: it will be much faster")
    assert p == {"unparsed": True}
    v, why = ex.verdict(10.0, 5.0, "correct (real CUDA)", p, None, None)
    assert v == "inconclusive" and "could not be parsed" in why


def test_vanished_target_is_not_reported_as_zero():
    pred = ex.parse_prediction(PRED)
    v, why = ex.verdict(18.5, 8.0, "correct (real CUDA)", pred, _prof(conv_kernel=13.9), _prof(fused=7.9))
    assert v == "inconclusive" and "0.00" not in why and "no longer" in why


def test_unknown_parent_latency_is_inconclusive():
    v, why = ex.verdict(None, 5.0, "correct (real CUDA)", None, None, None)
    assert v == "inconclusive" and "parent" in why


def test_bad_ncu_csv_does_not_break_report(tmp_path):
    run = _run_dir(tmp_path)
    for d in (run / "eval_outputs").iterdir():
        (d / "ncu_0.csv").write_text('"ID","Kernel Name"\n"",""\n"0"')
    assert "### 1.1" in ex.build_report(str(run), SOL)


def test_total_zero_shown():
    run = _run_dir(tmp_path := Path(__import__("tempfile").mkdtemp()))
    t = json.loads((run / "trace" / "trace.json").read_text())
    t["nodes"][1]["plan"] = "Prediction: conv: 1 ms -> 0.5 ms; total 0 ms -> 0 ms; because x"
    (run / "trace" / "trace.json").write_text(json.dumps(t))
    assert "total 0 -> 0 ms" in ex.build_report(str(run), SOL)


def test_cli_flag_without_value_prints_usage(capsys):
    import pytest
    with pytest.raises(SystemExit) as e:
        ex.main(["somerun", "--sol"])
    assert "usage" in str(e.value).lower() or "explain_run" in str(e.value)


def test_facts_text_mentions_multiples_only_when_given():
    assert "multiples of T_SOL" in hw.facts_text(SOL, "L2_25", multiples=True)
    assert "multiples of T_SOL" not in hw.facts_text(SOL, "L2_25", multiples=False)
