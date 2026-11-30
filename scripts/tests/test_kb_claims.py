# Tests for autocomp's kb_claims.py (experiment 10: claims about a step, and the deterministic checker).
#   python -m pytest scripts/tests/test_kb_claims.py -q
# Measurements shaped like experiment 05's L2 #25 step from "cuDNN conv + fused min/tanh" to "screen_and_refine".
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("kb_claims", REPO / "autocomp/autocomp/backend/kernelbench/kb_claims.py")
kc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kc)

CONV = "void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, false, false, true>(int, int)"
ADD = "void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<f>>>"
POST = "fused_min_tanh_kernel(float const*, float*, int, int, int, int)"
NEW = "void <unnamed>::screen_and_refine<0>(const float *, const float *)"
PACK = "<unnamed>::pack_weights(const float *, const float *, <unnamed>::Packed *)"


def row(name, ms, **kw):
    base = {"name": name, "ms": ms, "dram_pct": 10, "sm_pct": 50, "occupancy_pct": 30, "l1_hit_pct": 70,
            "l2_hit_pct": 80, "tensor_pct": 0, "regs": 64, "dram_bytes": 1e9, "bank_conflicts": 0, "instructions": 1e9}
    return base | kw


PARENT = {"total_ms": 19.1, "kernels": {CONV: 13.9, ADD: 2.9, POST: 1.4},
          "ncu": [row(CONV, 13.9, tensor_pct=1, sm_pct=80, dram_bytes=2.0e9, instructions=9e9),
                  row(ADD, 2.9, dram_bytes=4.2e9), row(POST, 1.4, dram_bytes=2.1e9)],
          "code": "x = self.conv(x)\n__global__ void fused_min_tanh_kernel() {}\n"}
CHILD = {"total_ms": 2.76, "kernels": {NEW: 2.6, PACK: 0.01},
         "ncu": [row(NEW, 2.6, tensor_pct=19, sm_pct=45, dram_bytes=0.6e9, instructions=2e9, regs=90),
                 row(PACK, 0.01, dram_bytes=1e5)],
         "code": "__global__ void pack_weights() {}\n__global__ void screen_and_refine() { __shared__ float s[64];"
                 " mma(acc, a, b); }\n"}


def verdict(claim, parent=PARENT, child=CHILD):
    return kc.check(claim, parent, child)[0]


def test_source_claims():
    assert verdict({"level": "source", "key": "fused", "kernels": ["implicit_convolve_sgemm", "elementwise_kernel",
                                                                    "fused_min_tanh"]}) == "verified"
    assert verdict({"level": "source", "key": "custom_kernel_added"}) == "verified"   # 1 -> 2 __global__
    assert verdict({"level": "source", "key": "tensor_core_code"}) == "verified"      # mma added
    assert verdict({"level": "source", "key": "vectorized_access"}) == "refuted"      # no float4 anywhere
    assert verdict({"level": "source", "key": "fused", "kernels": ["softmax"]}) == "unverifiable"  # not in parent
    assert verdict({"level": "source", "key": "rewrote_everything"}) == "unverifiable"


def test_hardware_claims():
    # the named kernel is new, so the whole program is compared: tensor pipe 1% -> ~19%
    assert verdict({"level": "hardware", "key": "tensor_cores_up", "kernel": "screen_and_refine"}) == "verified"
    assert verdict({"level": "hardware", "key": "dram_bytes_down", "kernel": ""}) == "verified"
    assert verdict({"level": "hardware", "key": "fewer_launches"}) == "verified"      # 3 -> 2 kernels
    assert verdict({"level": "hardware", "key": "bank_conflicts_down"}) == "refuted"  # 0 -> 0
    assert verdict({"level": "hardware", "key": "occupancy_up"}) == "refuted"         # 30% -> 30%


def test_amount_claims():
    assert verdict({"level": "amount", "key": "total_ms", "values": [19.1, 3.0]}) == "verified"   # 2.76 within 25%
    assert verdict({"level": "amount", "key": "total_ms", "values": [19.1, 10.0]}) == "refuted"
    assert verdict({"level": "amount", "key": "kernel_ms", "kernel": "fused_min_tanh", "values": [1.4, 0]}) == "verified"
    assert verdict({"level": "amount", "key": "total_ms", "values": "a lot"}) == "unverifiable"


def test_noise_nothing_changed_is_never_verified():
    """Same kernel measured twice: no claim that something changed may pass."""
    claims = ([{"level": "source", "key": k, "kernels": [POST]} for k in kc.SOURCE] +
              [{"level": "hardware", "key": k, "kernel": ""} for k in kc.HARDWARE])
    assert all(kc.check(c, PARENT, PARENT)[0] != "verified" for c in claims)


def test_parse_plan_with_json_block_and_coverage():
    plan = ('Fuse the conv with the reduction.\n```json\n{"source": [{"change": "fused", "kernels": '
            '["implicit_convolve_sgemm", "elementwise_kernel", "fused_min_tanh"]}], "hardware": [{"mechanism": '
            '"tensor_cores_up", "kernel": ""}], "amount": {"kernel": "screen_and_refine", "kernel_ms": [0, 2.5], '
            '"total_ms": [19.1, 3.0]}, "summary": "One fused tensor-core kernel."}\n```')
    obj = kc.parse(plan)
    checked = kc.check_all(obj, PARENT, CHILD)
    assert [c["verdict"] for c in checked] == ["verified", "verified", "verified", "verified"]
    assert kc.tally(checked) == {"verified": 4, "refuted": 0, "unverifiable": 0}
    assert abs(kc.coverage(checked, PARENT, CHILD) - 1.0) < 1e-9   # every saved ms is in a named, verified kernel
    note = kc.note_text("8.15", 19.1, 2.76, "correct", checked, summary=obj["summary"])
    assert note.startswith("Step 8.15: 19.1 -> 2.76 ms | predicted: ✓ fused")
    assert kc.parse("no claims here") is None and kc.claims_of(None) == []


def test_fused_matches_parent_kernels_by_identity():
    """'aten::min' matches the parent's reduce kernel; the child's new fused_..._min_... kernel must not count as it
    still running (smoke test, 2026-11-26: a correct fusion was refuted this way)."""
    red = "void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at::native::MinOps<float>>>"
    parent = {"kernels": {CONV: 13.9, red: 1.6, ADD: 2.9}}
    child = {"kernels": {CONV: 13.9, "fused_bias_min_tanh_kernel(float const*)": 1.4}}
    claim = {"level": "source", "key": "fused", "kernels": ["aten::min", "elementwise_kernel", "fused_bias_min_tanh_kernel"]}
    assert kc.check(claim, parent, child)[0] == "verified"


# ---------------------------------------------------------------- experiment 11: the search record
PRED = {"source": [{"change": "fused", "kernels": ["elementwise_kernel", "fused_min_tanh"]}],
        "hardware": [{"mechanism": "dram_bytes_down", "kernel": ""}], "amount": {"total_ms": [19.1, 3.0]}}


def entries():
    checked = kc.check_all(PRED, PARENT, CHILD)
    return {arm: kc.record_entry(arm, "5.3", "4.1", 19.1, 2.76, PRED, checked, PARENT, CHILD) for arm in kc.RECORD_ARMS}


def test_record_arms_differ_only_in_what_they_add():
    e = entries()
    common = "5.3 (from 4.1) | tried: fused ['elementwise_kernel', 'fused_min_tanh'] | predicted: dram_bytes_down; total_ms [19.1, 3.0] | 19.1 -> 2.76 ms"
    assert e["control"] == common
    assert e["raw"].startswith(common + " | counters: ") and e["explainable"].startswith(common + " | checked: ")


def test_control_sees_no_counters_and_raw_sees_no_verdicts():
    e = entries()
    # the only measured values in control are the latencies (its prediction names a mechanism, not a counter value)
    assert e["control"].count(" -> ") == 1 and "counters:" not in e["control"] and "✓" not in e["control"]
    assert all(f in e["raw"] for f in kc.COUNTERS) and not any(m in e["raw"] for m in "✓✗?")
    assert "moved: " in e["explainable"] and "tensor_pct up 0.764 -> 18.9" in e["explainable"]


def test_failed_step_is_the_same_in_every_arm():
    fails = {kc.record_entry(arm, "5.4", "4.1", 19.1, None, PRED) for arm in kc.RECORD_ARMS}
    assert len(fails) == 1 and fails.pop().endswith(kc.FAILED)


def test_moved_is_empty_for_the_same_measurements():
    assert kc.moved(PARENT, PARENT) == []


def test_record_text_puts_lineage_first_and_caps():
    rec = [{"step": f"{i}.0", "parent": "0", "text": f"e{i}"} for i in range(1, 30)]
    rec.append({"step": "30.1", "parent": "3.0", "text": "child-of-here"})
    text = kc.record_text("control", rec, ["0", "2.0", "3.0"])
    lines = [l for l in text.splitlines() if l.startswith("- ")]
    assert len(lines) == kc.RECORD_MAX and "- e2" in lines and "- e3" in lines and "- child-of-here" in lines
    assert text.startswith("You are improving kernel 3.0, reached by steps 0 -> 2.0 -> 3.0.")
    assert lines.index("- e2") < lines.index("- e3")   # search order kept


# ---------------------------------------------------------------- experiment 12: the time-attributed record


def test_attributed_entry_ties_claims_to_time_and_has_no_moved_list():
    e = entries()["attributed"]
    common = "5.3 (from 4.1) | tried: fused ['elementwise_kernel', 'fused_min_tanh'] | predicted: dram_bytes_down; total_ms [19.1, 3.0] | 19.1 -> 2.76 ms"
    assert e.startswith(common + " | time: implicit_convolve_sgemm<float, float,... 13.9 -> gone ms")
    assert "limit now: <unnamed>::screen_and_refine<0> 2.6 ms, DRAM 10% / SM 45% of peak: neither" in e
    assert "dram_bytes (whole program) 8.300e+09 -> 6.001e+08; total 19.1 -> 2.76 ms: faster)" in e
    assert "moved:" not in e


def test_attributed_says_no_faster_and_names_the_bound():
    child = PARENT | {"ncu": [row(CONV, 13.9, dram_pct=85, sm_pct=40, bank_conflicts=0)] + PARENT["ncu"][1:]}
    parent = PARENT | {"ncu": [row(CONV, 13.9, dram_pct=85, sm_pct=40, bank_conflicts=1e7)] + PARENT["ncu"][1:]}
    pred = {"hardware": [{"mechanism": "bank_conflicts_down", "kernel": "implicit_convolve_sgemm"}]}
    e = kc.record_entry("attributed", "6.1", "5.3", 19.1, 19.1, pred, kc.check_all(pred, parent, child), parent, child)
    assert "time: no kernel changed" in e and "DRAM 85% / SM 40% of peak: memory-bound" in e
    assert "✓ bank_conflicts_down" in e and "kernel 13.9 -> 13.9 ms: no faster" in e


# ---------------------------------------------------------------- experiments 13-14: the current-kernel block
TENSORS = [["the conv2d output", 2.1e9], ["the input x", 0.54e9]]
SOL = {"bytes": 0.57e9, "t_sol_ms": 0.56}
CUR = {"kernels": {CONV: 3.35, POST: 1.46},
       "ncu": [row(CONV, 3.35, dram_pct=41, sm_pct=59, tensor_pct=59, dram_bytes=2.6e9),
               row(POST, 1.46, dram_pct=88, sm_pct=31, tensor_pct=0, dram_bytes=2.15e9),
               row(ADD, 0.85, dram_pct=64, sm_pct=37, tensor_pct=3, dram_bytes=1.06e9)]}


def test_current_raw_and_explained_show_the_same_kernels():
    raw, expl = kc.current_text("raw", CUR, SOL, TENSORS, 6.5), kc.current_text("explained", CUR, SOL, TENSORS, 6.5)
    assert "1.46 ms, DRAM 88% of peak, SM 31% of peak, Tensor Cores 0% of peak, DRAM traffic 2.15 GB" in raw
    assert "the conv2d output is 2.10 GB" in raw and "bound" not in raw and "Why" not in raw
    assert "memory-bound (DRAM at 88% of peak)" in expl and "1x the size of the conv2d output" in expl
    assert "2x the size of the input x" in expl  # 1.06 GB: the closest match (fewest multiples)
    assert "takes 11.6x the speed-of-light time" in expl and "the minimum is 0.57 GB" in expl


def test_current_text_needs_counters_and_facts():
    assert kc.current_text("explained", {"kernels": {}}, SOL, TENSORS, 6.5) == ""
    assert kc.current_text("raw", CUR, None, TENSORS, 6.5) == ""


# ---------------------------------------------------------------- experiment 15: the explained path
EXPL = [{"level": "source", "key": "fused", "kernels": ["fused_min_tanh"], "verdict": "verified", "evidence": "1/1 gone"},
        {"level": "hardware", "key": "dram_bytes_down", "kernel": "", "verdict": "refuted", "evidence": "dram 1 -> 1"}]


def test_explanation_part_checked_keeps_only_verified_and_drops_a_refuted_summary():
    assert kc.explanation_part(True, EXPL, "Fusing saves traffic.") == \
        "explained: verified: fused ['fused_min_tanh'] (1/1 gone)"
    assert kc.explanation_part(False, EXPL, "Fusing saves traffic.") == \
        "explained: Fusing saves traffic. | claims: fused ['fused_min_tanh']; dram_bytes_down"
    assert kc.explanation_part(True, [], None) == "explained: verified: none"


def test_explained_arms_add_text_only_where_the_arm_says():
    rec = [{"step": "1.0", "parent": "0", "text": "e1", "expl_checked": "C1", "expl_unchecked": "U1"},
           {"step": "2.0", "parent": "1.0", "text": "e2", "expl_checked": "C2", "expl_unchecked": "U2"},
           {"step": "2.1", "parent": "1.0", "text": "e3", "expl_checked": "C3", "expl_unchecked": "U3"}]
    path = ["0", "1.0", "2.0"]
    lines = lambda arm: [l for l in kc.record_text(arm, rec, path).splitlines() if l.startswith("- ")]
    assert lines("control") == ["- e1", "- e2", "- e3"]
    assert lines("path_unchecked") == ["- e1 | U1", "- e2 | U2", "- e3"]
    assert lines("path_checked") == ["- e1 | C1", "- e2 | C2", "- e3"]
    assert lines("tree_checked") == ["- e1 | C1", "- e2 | C2", "- e3 | C3"]
