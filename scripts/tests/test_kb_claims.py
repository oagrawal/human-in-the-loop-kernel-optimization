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
